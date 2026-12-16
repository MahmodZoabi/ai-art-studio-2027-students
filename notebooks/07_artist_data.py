"""Part 2, step 7: build the artist-classifier dataset.

Classes: the 9 artists of the app's style gallery + "Photograph".
- Paintings, drawings and prints come from two CC0 open-access museum APIs
  (the gallery itself comes from the first one):
    Art Institute of Chicago  https://api.artic.edu   (public-domain works)
    The Metropolitan Museum   https://metmuseum.github.io (public-domain works)
    Wikidata + Wikimedia Commons: paintings (instance of "painting") whose creator
    is the artist, with their Commons image (public-domain 2D artworks)
  Sculpture, ceramics, textiles, photographs and similar objects are dropped.
- "Photograph": 250 photos from our Part 1 TRAINING split (Oxford-IIIT Pet), so
  the classifier can tell when an output still looks like a plain photo.
- Images are stored small (shorter side 320) to keep the download fast.
- Near-duplicates (pHash, as in Part 1) are grouped and kept in one split;
  prints often exist as several impressions in different museums. Split is
  70/15/15 per class; the 20 gallery paintings are forced into train.

Outputs: data/artists/..., data/artists_splits.csv, data/artists_meta.json,
         outputs/part2/artist_class_counts.png

Run from the repository root:  python notebooks/07_artist_data.py
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

from part2_common import MANIFEST, OUT, REPO

DATA = REPO / "data"
ART_DIR = DATA / "artists"
HEADERS = {"User-Agent": "TAU deep-learning course project (student use)",
           "AIC-User-Agent": "TAU deep-learning course project (student use)"}

# class name (as in the gallery manifest) -> lowercase substrings that identify the artist
ARTISTS = {
    "Vincent van Gogh": ["van gogh"],
    "Paul Cezanne": ["cezanne"],
    "Georges Seurat": ["seurat"],
    "Paul Gauguin": ["gauguin"],
    "Henri de Toulouse-Lautrec": ["toulouse-lautrec", "toulouse lautrec"],
    "Paul Signac": ["signac"],
    "Henri Edmond Cross": ["henri edmond cross", "henri-edmond cross"],
    "Odilon Redon": ["redon"],
    "Édouard Jean Vuillard": ["vuillard"],
}
# English Wikidata labels of each artist (several spellings are tried)
WD_LABELS = {
    "Vincent van Gogh": ["Vincent van Gogh"],
    "Paul Cezanne": ["Paul Cézanne"],
    "Georges Seurat": ["Georges Seurat"],
    "Paul Gauguin": ["Paul Gauguin"],
    "Henri de Toulouse-Lautrec": ["Henri de Toulouse-Lautrec"],
    "Paul Signac": ["Paul Signac"],
    "Henri Edmond Cross": ["Henri-Edmond Cross", "Henri Edmond Cross"],
    "Odilon Redon": ["Odilon Redon"],
    "Édouard Jean Vuillard": ["Édouard Vuillard", "Edouard Vuillard"],
}
PHOTO = "Photograph"
STATUS: dict[str, int] = {}
DROP = ["sculpture", "ceramic", "vessel", "textile", "furniture", "jewel", "photograph", "book",
        "metal", "glass", "costume", "medal", "coin"]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return s.lower()


def matches(artist_field: str, aliases: list[str]) -> bool:
    a = norm(artist_field)
    return any(al in a for al in aliases) and not a.startswith(("after ", "copy after", "imitator"))


def keep_kind(classification: str) -> bool:
    c = norm(classification)
    return not any(d in c for d in DROP)


def get_json(url, params=None, tries=3):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=60)
            STATUS[url.split("/")[2]] = r.status_code
            if r.status_code == 200:
                return r.json()
        except requests.RequestException as e:
            STATUS[url.split("/")[2]] = type(e).__name__
        time.sleep(1.5 * (k + 1))
    return None


def wikidata_items(name):
    out, seen = [], set()
    for label in WD_LABELS[name]:
        q = ('SELECT ?item ?image ?title WHERE { ?creator rdfs:label "%s"@en . '
             '?item wdt:P170 ?creator ; wdt:P31 wd:Q3305213 ; wdt:P18 ?image . '
             'OPTIONAL { ?item rdfs:label ?title FILTER(LANG(?title) = "en") } }' % label)
        js = get_json("https://query.wikidata.org/sparql", {"query": q, "format": "json"})
        for b in (js or {}).get("results", {}).get("bindings", []):
            qid = b["item"]["value"].rsplit("/", 1)[-1]
            if qid in seen:
                continue
            seen.add(qid)
            img = b["image"]["value"].replace("http://", "https://")
            out.append({"source": "wikidata", "object_id": qid, "title": b.get("title", {}).get("value", ""),
                        "kind": "painting", "url": img + "?width=400"})
    return out


def aic_items(name, aliases, max_pages):
    out = []
    for page in range(1, max_pages + 1):
        js = get_json("https://api.artic.edu/api/v1/artworks/search", {
            "q": name, "query[term][is_public_domain]": "true", "limit": 100, "page": page,
            "fields": "id,title,artist_title,image_id,classification_title,is_public_domain"})
        if not js or not js.get("data"):
            break
        for d in js["data"]:
            if d.get("image_id") and d.get("is_public_domain") and matches(d.get("artist_title"), aliases) \
                    and keep_kind(d.get("classification_title")):
                out.append({"source": "aic", "object_id": d["id"], "title": d.get("title", ""),
                            "kind": d.get("classification_title", ""),
                            "url": f"https://www.artic.edu/iiif/2/{d['image_id']}/full/400,/0/default.jpg"})
        if page * 100 >= js.get("pagination", {}).get("total", 0):
            break
    return out


def met_items(name, aliases, cap):
    js = get_json("https://collectionapi.metmuseum.org/public/collection/v1/search",
                  {"q": name, "artistOrCulture": "true", "hasImages": "true"})
    ids = (js or {}).get("objectIDs") or []
    ids = ids[:cap]

    def one(oid):
        d = get_json(f"https://collectionapi.metmuseum.org/public/collection/v1/objects/{oid}")
        if not d or not d.get("isPublicDomain") or not d.get("primaryImageSmall"):
            return None
        if not matches(d.get("artistDisplayName"), aliases) or not keep_kind(d.get("classification")):
            return None
        return {"source": "met", "object_id": oid, "title": d.get("title", ""),
                "kind": d.get("classification", ""), "url": d["primaryImageSmall"]}

    with ThreadPoolExecutor(8) as ex:
        return [x for x in ex.map(one, ids) if x]


def download(item, folder: Path):
    path = folder / f"{item['source']}_{item['object_id']}.jpg"
    if path.exists():
        return path
    for k in range(3):
        try:
            r = requests.get(item["url"], headers=HEADERS, timeout=60)
            if r.status_code == 429:
                time.sleep(5 * (k + 1))
                continue
            if r.status_code == 200:
                im = Image.open(io.BytesIO(r.content)).convert("RGB")
                w, h = im.size
                s = 320 / min(w, h)
                if s < 1:
                    im = im.resize((round(w * s), round(h * s)), Image.Resampling.BICUBIC)
                im.save(path, quality=92)
                return path
        except Exception:
            pass
        time.sleep(1.5 * (k + 1))
    return None


def load_split_tools():
    spec = importlib.util.spec_from_file_location("split01", REPO / "notebooks" / "01_data_split.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.phash, mod.popcount64, mod.UnionFind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-artist", type=int, default=200)
    ap.add_argument("--met-cap", type=int, default=400, help="Met search hits to inspect per artist")
    ap.add_argument("--aic-pages", type=int, default=4)
    ap.add_argument("--photos", type=int, default=250)
    ap.add_argument("--skip-met", action="store_true", help="skip the Met API if it is blocked")
    ap.add_argument("--hash-threshold", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    gallery_aic = {m["source"]["object_id"] for m in MANIFEST if "artic" in m["source"].get("page", "")}

    rows = []
    for name, aliases in ARTISTS.items():
        folder = ART_DIR / norm(name).replace(" ", "_")
        folder.mkdir(parents=True, exist_ok=True)
        by_src = {"aic": aic_items(name, aliases, args.aic_pages),
                  "met": met_items(name, aliases, args.met_cap) if not args.skip_met else [],
                  "wikidata": wikidata_items(name)}
        items = [it for src in by_src.values() for it in src]
        # gallery paintings first so they are always kept, then a random subset
        items.sort(key=lambda it: not (it["source"] == "aic" and it["object_id"] in gallery_aic))
        gal = [it for it in items if it["source"] == "aic" and it["object_id"] in gallery_aic]
        rest = [it for it in items if it not in gal]
        rng.shuffle(rest)
        items = gal + rest[: max(0, args.max_per_artist - len(gal))]
        with ThreadPoolExecutor(6) as ex:
            paths = list(ex.map(lambda it: download(it, folder), items))
        n_ok = 0
        for it, p in zip(items, paths):
            if p is None:
                continue
            n_ok += 1
            rows.append({"path": str(p.relative_to(DATA)).replace("\\", "/"), "class": name,
                         "source": it["source"], "object_id": it["object_id"], "kind": it["kind"],
                         "title": it["title"], "gallery": it["source"] == "aic" and it["object_id"] in gallery_aic})
        print(f"{name:28s} aic {len(by_src['aic']):4d}  met {len(by_src['met']):4d}  "
              f"wikidata {len(by_src['wikidata']):4d}  kept {len(items):4d}  downloaded {n_ok:4d}")

    print("last HTTP status per host:", STATUS)
    pets = pd.read_csv(DATA / "pets_splits.csv")
    pets = pets[pets["split"] == "train"].sample(args.photos, random_state=args.seed)
    for p in pets["path"]:
        rows.append({"path": p, "class": PHOTO, "source": "oxford-pets-train", "object_id": "", "kind": "photo",
                     "title": "", "gallery": False})
    df = pd.DataFrame(rows)

    # near-duplicate groups (pHash), as in Part 1
    phash, popcount64, UnionFind = load_split_tools()
    hashes = np.array([phash(Image.open(DATA / p)) for p in df["path"]], dtype=np.uint64)
    uf = UnionFind(len(df))
    for s in range(0, len(df), 512):
        dist = popcount64(hashes[s:s + 512, None] ^ hashes[None, :])
        for a, b in zip(*np.nonzero(dist <= args.hash_threshold)):
            if a + s < b:
                uf.union(int(a + s), int(b))
    df["group"] = [uf.find(i) for i in range(len(df))]

    classes = list(ARTISTS) + [PHOTO]
    df["label_idx"] = df["class"].map({c: i for i, c in enumerate(classes)})
    df["species_idx"] = 0
    split_of = {}
    for g, sub in df.groupby("group"):
        if sub["gallery"].any():
            split_of[g] = "train"
    for c in classes:
        groups = [g for g in df[df["class"] == c]["group"].unique() if g not in split_of]
        rng.shuffle(groups)
        sizes = df.groupby("group").size()
        n = int(sizes[groups].sum())
        quota = {"test": round(0.15 * n), "val": round(0.15 * n)}
        filled = {"test": 0, "val": 0}
        for g in groups:
            tgt = next((s for s in ("test", "val") if filled[s] < quota[s]), "train")
            split_of[g] = tgt
            if tgt != "train":
                filled[tgt] += int(sizes[g])
    df["split"] = df["group"].map(split_of)
    df.to_csv(DATA / "artists_splits.csv", index=False)

    counts = df.groupby(["class", "split"]).size().unstack(fill_value=0).reindex(classes)
    meta = {"source": "Art Institute of Chicago API + Metropolitan Museum Open Access API (CC0) + Wikidata/Wikimedia "
                      "Commons (public-domain paintings); "
                      "Photograph class from the Oxford-IIIT Pet training split",
            "classes": classes, "species_names": ["all"], "species_of_class": [0] * len(classes),
            "counts": {c: {s: int(v) for s, v in row.items()} for c, row in counts.iterrows()},
            "by_source": df.groupby(["class", "source"]).size().unstack(fill_value=0).to_dict(orient="index"),
            "near_duplicate_groups": int((df.groupby("group").size() > 1).sum()),
            "split_sizes": df["split"].value_counts().to_dict()}
    (DATA / "artists_meta.json").write_text(json.dumps(meta, indent=2, default=int))
    print(counts)
    print("split sizes:", meta["split_sizes"], "| near-duplicate groups:", meta["near_duplicate_groups"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax = counts.plot(kind="barh", stacked=True, figsize=(9, 5))
    ax.set_xlabel("images")
    ax.set_title("Artist classifier data: images per class and split")
    plt.tight_layout()
    plt.savefig(OUT / "artist_class_counts.png", dpi=150)


if __name__ == "__main__":
    main()
