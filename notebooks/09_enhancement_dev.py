"""Part 2, step 9: develop the classifier-guided enhancement on the dev set.

For every dev pair, the frozen baseline is run with the style weight scaled by
0.1, 0.3, 1, 3 and 10. Each output gets
  p   = artist classifier's probability for the painting's artist
  cos = Part 1 analyzer feature similarity to the original photo
Then several versions of the selection rule (candidate set x delta) are
compared, so we can choose one and freeze it.

  python notebooks/09_enhancement_dev.py
  -> outputs/part2/dev/enhance_sheet.jpg, enhance_rules.md, enhance_log.json
  python notebooks/09_enhancement_dev.py --freeze --multipliers 0.3 1 3 --delta 0.05
  -> writes the enhancement into student/checkpoints/style_policy.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from part2_common import ARTIST_OF, CKPT, OUT, _font, contact_sheet, dev_pairs, open_rgb, read_policy, write_policy
from style_enhance import Scorers
from style_transfer import GatysStyleTransfer, StyleConfig

ALL_M = [0.1, 0.3, 1.0, 3.0, 10.0]
RULES = [(ms, d) for ms in ([1, 3], [0.3, 1, 3], [0.1, 0.3, 1, 3, 10]) for d in (0.02, 0.05, 0.1)]


def select(ms, delta, rec):
    idx = [ALL_M.index(m) for m in ms]
    base = ALL_M.index(1.0)
    allowed = [i for i in idx if rec["cos"][i] >= rec["cos"][base] - delta]
    return max(allowed, key=lambda i: (rec["p"][i], i == base))


def annotate(im, text, highlight=False):
    im = im.copy()
    im.thumbnail((260, 260))
    bar = Image.new("RGB", (im.width, 22), "white")
    ImageDraw.Draw(bar).text((3, 3), text, fill="black", font=_font(13))
    out = Image.new("RGB", (im.width, im.height + 22), "white")
    out.paste(im, (0, 0))
    out.paste(bar, (0, im.height))
    return ImageOps.expand(out, border=4, fill="#e8590c") if highlight else out


def base_config() -> StyleConfig:
    b = read_policy().get("baseline")
    if not b:
        raise SystemExit("Freeze the baseline first: python notebooks/06_style_dev_grid.py --freeze ...")
    return StyleConfig(size=b["size"], steps=b["steps"], content_weight=b["content_weight"],
                       style_weight=b["style_weight"], content_layer=b["content_layer"],
                       style_layer_weights=b["style_layer_weights"], init=b.get("init", "content"),
                       tv_weight=b.get("tv_weight", 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--multipliers", type=float, nargs="+", default=[0.3, 1, 3])
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()

    if args.freeze:
        policy = read_policy()
        policy["status"] = "baseline and enhancement frozen"
        policy["enhancement"] = {
            "name": "classifier-ranked style strength",
            "description": "run the baseline with style_weight x each multiplier; keep the output with the highest "
                           "artist-classifier probability among those whose analyzer content similarity is at least "
                           "the baseline's minus delta",
            "multipliers": sorted(set(args.multipliers) | {1.0}), "delta": args.delta,
            "uses_search": True, "trials": len(set(args.multipliers) | {1.0}),
            "artist_classifier": "artist_classifier.pt", "content_model": "analyzer_final.pt"}
        write_policy(policy)
        return

    cfg = base_config()
    st = GatysStyleTransfer(pretrained=not args.no_pretrained)
    sc = Scorers(CKPT / "artist_classifier.pt", CKPT / "analyzer_final.pt", st.device)
    (OUT / "dev").mkdir(parents=True, exist_ok=True)
    recs, rows, labels = [], [], []
    for photo, painting in dev_pairs():
        content, style = open_rgb(photo), open_rgb(painting)
        artist = ARTIST_OF[painting.name]
        imgs, secs = [], []
        for m in ALL_M:
            r = st.run(content, style, replace(cfg, style_weight=cfg.style_weight * m))
            imgs.append(r["image"])
            secs.append(r["seconds"])
            r["image"].save(OUT / "dev" / f"enh_{photo.stem}_x{m:g}.png")
        p = sc.artist_probs(imgs)[:, sc.class_index(artist)]
        cos = sc.content_similarity(imgs, content)
        rec = {"photo": photo.name, "painting": painting.name, "artist": artist,
               "p": p.tolist(), "cos": cos.tolist(), "seconds": secs}
        recs.append(rec)
        chosen = select([0.3, 1, 3], 0.05, rec)
        rows.append([content, style] + [annotate(im, f"p={p[i]:.2f} cos={cos[i]:.2f}", i == chosen)
                                        for i, im in enumerate(imgs)])
        labels.append(f"{photo.stem[:18]}\n{artist.split()[-1]}")
        print(f"{photo.name:24s} {artist:26s} p={np.round(p, 2)} cos={np.round(cos, 2)}")
    contact_sheet(rows, labels, ["photo", "painting"] + [f"x{m:g}" for m in ALL_M],
                  OUT / "dev" / "enhance_sheet.jpg", cell=270,
                  title="Style weight x multiplier. Orange = choice of rule {0.3,1,3}, delta 0.05")
    (OUT / "dev" / "enhance_log.json").write_text(json.dumps(recs, indent=2))

    base = ALL_M.index(1.0)
    lines = ["| Candidates | delta | kept baseline | mean chosen multiplier | mean p gain | mean cos change |",
             "|---|---|---|---|---|---|"]
    for ms, d in RULES:
        ch = [select(ms, d, r) for r in recs]
        lines.append(f"| {ms} | {d} | {np.mean([c == base for c in ch]):.0%} | "
                     f"{np.exp(np.mean([np.log(ALL_M[c]) for c in ch])):.2f} | "
                     f"{np.mean([r['p'][c] - r['p'][base] for r, c in zip(recs, ch)]):+.3f} | "
                     f"{np.mean([r['cos'][c] - r['cos'][base] for r, c in zip(recs, ch)]):+.3f} |")
    (OUT / "dev" / "enhance_rules.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nLook at enhance_sheet.jpg: do the orange choices look better than the x1 baseline? "
          "Then freeze one rule with --freeze --multipliers ... --delta ...")


if __name__ == "__main__":
    main()
