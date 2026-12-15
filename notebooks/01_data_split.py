"""Part 1, step 1: download Oxford-IIIT Pet, find near-duplicates, split.

What it does
  1. Downloads Oxford-IIIT Pet (37 breeds, 12 cats + 25 dogs) into data/.
     We pool the official trainval and test lists and make our own split,
     so duplicates can be checked across the whole dataset.
  2. Computes a perceptual hash (pHash, 64 bits) and an MD5 for every image.
     Images whose hashes differ in <= --hash-threshold bits, or are byte
     identical, are linked; linked images form one "duplicate group".
  3. Splits 70/15/15 (train/val/test), stratified by breed, assigning whole
     groups to one split, so duplicates and edited copies never leak between
     train and test.
  4. Saves resized copies (shorter side 320 px) to data/pets_320/ so training
     does not decode full-size JPEGs every epoch.

Outputs
  data/pets_splits.csv          one row per image: path, breed, species, split, group
  data/pets_meta.json           classes, source, duplicate stats, split sizes, class counts
  outputs/part1/class_distribution.png
  outputs/part1/duplicate_groups.png   examples of the groups found (check them by eye)

Run from the repository root:
  python notebooks/01_data_split.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
OUT = REPO / "outputs" / "part1"
RESIZED_DIR = "pets_320"
SOURCE = ("Oxford-IIIT Pet Dataset, Parkhi et al., CVPR 2012, "
          "https://www.robots.ox.ac.uk/~vgg/data/pets/ (CC BY-SA 4.0)")


def phash(img: Image.Image) -> int:
    """64-bit perceptual hash: low-frequency DCT of a 32x32 grey image vs its median."""
    g = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = dctn(g, type=2, norm="ortho")[:8, :8]
    bits = (low > np.median(low)).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def popcount64(x: np.ndarray) -> np.ndarray:
    """Number of set bits in each uint64."""
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def pretty(key: str) -> str:
    return key.replace("_", " ").title()


def download(data_dir: Path) -> Path:
    from torchvision.datasets import OxfordIIITPet
    for split in ("trainval", "test"):
        OxfordIIITPet(root=str(data_dir), split=split, download=True)
    return data_dir / "oxford-iiit-pet" / "images"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", type=Path, default=None,
                    help="folder of Pets JPEGs; default downloads to data/oxford-iiit-pet/images")
    ap.add_argument("--hash-threshold", type=int, default=5,
                    help="max differing pHash bits (out of 64) to call two images duplicates")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    DATA.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    images_dir = args.images_dir or download(DATA)
    resized_root = DATA / RESIZED_DIR
    resized_root.mkdir(exist_ok=True)

    # 1. Read every image once: label, hashes, resized copy.
    rows, hashes, md5s, unreadable = [], [], [], []
    files = sorted(images_dir.glob("*.jpg"))
    print(f"{len(files)} files in {images_dir}")
    for i, f in enumerate(files):
        key = f.stem.rsplit("_", 1)[0]          # "Abyssinian_12" -> "Abyssinian"
        try:
            with Image.open(f) as im:
                img = im.convert("RGB")
        except Exception as e:                   # a few files in Pets are broken
            unreadable.append(f.name)
            print(f"  skip {f.name}: {e}")
            continue
        md5s.append(hashlib.md5(f.read_bytes()).hexdigest())
        hashes.append(phash(img))
        w, h = img.size
        scale = 320 / min(w, h)
        if scale < 1:
            img = img.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
        out = resized_root / f.name
        img.save(out, quality=95)
        rows.append({
            "path": f"{RESIZED_DIR}/{f.name}",
            "file": f.name,
            "breed_key": key,
            "breed": pretty(key),
            # Pets convention: cat breed file names start with a capital letter.
            "species": "Cat" if key[0].isupper() else "Dog",
        })
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(files)}")
    df = pd.DataFrame(rows)
    n = len(df)

    # 2. Link near-duplicates (pHash) and exact duplicates (MD5).
    h = np.array(hashes, dtype=np.uint64)
    uf = UnionFind(n)
    pairs = []
    for start in range(0, n, 512):
        block = h[start:start + 512, None] ^ h[None, :]
        dist = popcount64(block)
        ii, jj = np.nonzero(dist <= args.hash_threshold)
        for a, b in zip(ii + start, jj):
            if a < b:
                uf.union(a, b)
                pairs.append((int(a), int(b), int(dist[a - start, b])))
    by_md5 = defaultdict(list)
    for idx, m in enumerate(md5s):
        by_md5[m].append(idx)
    exact = 0
    for idxs in by_md5.values():
        for b in idxs[1:]:
            uf.union(idxs[0], b)
            exact += 1
    df["group"] = [uf.find(i) for i in range(n)]
    sizes = df.groupby("group").size()
    dup_groups = sizes[sizes > 1]
    cross_breed = int((df.groupby("group")["breed_key"].nunique() > 1).sum())
    print(f"{len(pairs)} near-duplicate pairs, {exact} exact duplicates, "
          f"{len(dup_groups)} groups with >1 image ({int(dup_groups.sum())} images), "
          f"{cross_breed} groups mixing breeds")

    # 3. Group-aware stratified split. Each group goes to one split as a unit,
    #    and is counted under its majority breed.
    classes = sorted(df["breed_key"].unique(), key=lambda k: pretty(k))
    class_idx = {k: i for i, k in enumerate(classes)}
    species_names = ["Cat", "Dog"]
    df["label_idx"] = df["breed_key"].map(class_idx)
    df["species_idx"] = df["species"].map({s: i for i, s in enumerate(species_names)})
    group_breed = df.groupby("group")["breed_key"].agg(lambda s: s.mode().iloc[0])
    rng = np.random.default_rng(args.seed)
    split_of_group = {}
    for breed in classes:
        groups = group_breed[group_breed == breed].index.to_numpy().copy()
        rng.shuffle(groups)
        n_breed = int(sizes[groups].sum())
        quota = {"test": round(args.test_frac * n_breed), "val": round(args.val_frac * n_breed)}
        filled = {"test": 0, "val": 0}
        for g in groups:
            target = next((s for s in ("test", "val") if filled[s] < quota[s]), "train")
            split_of_group[g] = target
            if target != "train":
                filled[target] += int(sizes[g])
    df["split"] = df["group"].map(split_of_group)
    df.drop(columns=["file"]).to_csv(DATA / "pets_splits.csv", index=False)

    # 4. Record everything the report needs.
    counts = (df.groupby(["breed", "split"]).size().unstack(fill_value=0)
              .reindex(columns=["train", "val", "test"]).reindex([pretty(k) for k in classes]))
    meta = {
        "source": SOURCE,
        "classes": [pretty(k) for k in classes],
        "class_keys": classes,
        "species_names": species_names,
        "species_of_class": [0 if k[0].isupper() else 1 for k in classes],
        "num_images": n,
        "unreadable_files": unreadable,
        "hash": {"method": "pHash 64-bit (DCT 8x8 of 32x32 grey) + MD5",
                 "threshold_bits": args.hash_threshold,
                 "near_duplicate_pairs": len(pairs), "exact_duplicates": exact,
                 "groups_with_duplicates": int(len(dup_groups)),
                 "images_in_duplicate_groups": int(dup_groups.sum()),
                 "groups_mixing_breeds": cross_breed},
        "split_fracs": {"train": 1 - args.val_frac - args.test_frac,
                        "val": args.val_frac, "test": args.test_frac},
        "split_sizes": {s: int((df["split"] == s).sum()) for s in ("train", "val", "test")},
        "species_counts": {s: {sp: int(((df["split"] == s) & (df["species"] == sp)).sum())
                               for sp in species_names} for s in ("train", "val", "test")},
        "class_counts": {b: {s: int(v) for s, v in row.items()} for b, row in counts.iterrows()},
        "seed": args.seed,
    }
    (DATA / "pets_meta.json").write_text(json.dumps(meta, indent=2))
    leak = df.groupby("group")["split"].nunique().max()
    assert leak == 1, "a duplicate group was split across sets"
    print("split sizes:", meta["split_sizes"])

    # Figures for the report.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax = counts.plot(kind="bar", stacked=True, figsize=(14, 5), width=0.85)
    ax.set_ylabel("images")
    ax.set_title("Oxford-IIIT Pet: images per breed and split")
    plt.tight_layout()
    plt.savefig(OUT / "class_distribution.png", dpi=150)
    plt.close()

    show = list(dup_groups.sort_values(ascending=False).index[:12])
    if show:
        cols = 4
        fig, axes = plt.subplots(len(show), cols, figsize=(cols * 2.4, len(show) * 2.4))
        axes = np.atleast_2d(axes)
        for r, g in enumerate(show):
            members = df[df["group"] == g].head(cols)
            for c in range(cols):
                a = axes[r, c]
                a.axis("off")
                if c < len(members):
                    m = members.iloc[c]
                    a.imshow(Image.open(DATA / m["path"]))
                    a.set_title(f"{m['breed']}\n{m['split']}", fontsize=7)
        plt.suptitle(f"Duplicate groups (pHash <= {args.hash_threshold} bits or identical bytes)")
        plt.tight_layout()
        plt.savefig(OUT / "duplicate_groups.png", dpi=120)
        plt.close()
    print(f"wrote {DATA / 'pets_splits.csv'}, {DATA / 'pets_meta.json'} and figures in {OUT}")


if __name__ == "__main__":
    main()
