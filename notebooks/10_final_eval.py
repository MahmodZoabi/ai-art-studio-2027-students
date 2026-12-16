"""Part 2, step 10: final evaluation on the 20 held-out photos (run ONCE, after freezing).

Requirements it follows: 20 personal photos never used before, at least 5
different paintings, baseline and enhanced at the same resolution and settings,
extra computation reported, side-by-side images for every pair.

Pairs: materials/content/final/pairs.csv (photo,painting). If it does not exist
a fixed round-robin over 7 paintings is written first; edit it BEFORE running
if you want specific pairings, never after seeing results.

The enhanced run includes the baseline as its x1 candidate (same settings and
seed), so the baseline output is exactly the frozen baseline.

Metrics per output (the first two are what the enhancement optimises, so they
are reported but are not proof on their own):
  artist_prob     artist classifier, target artist          (selection signal)
  content_sim     Part 1 analyzer feature similarity          (selection signal)
  style_loss      Gram-matrix distance to the painting (VGG)  (independent of the classifier)
  ssim            structural similarity to the photo, grey    (independent content check)
Plus a blind A/B sheet so the team can vote without knowing which is which.

Outputs: outputs/part2/final/ (appendix images, sheet, metrics.csv, summary.md,
         blind/ + blind_key.csv + votes_template.csv)
"""

from __future__ import annotations

import argparse
import csv
import json
import random

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

from part2_common import (ARTIST_OF, CKPT, FINAL_DIR, OUT, STYLES, contact_sheet, images_in, open_rgb, read_policy)
from style_enhance import Scorers, candidate_multipliers, enhance
from style_transfer import GatysStyleTransfer, StyleConfig

EVAL_STYLES = ["vangogh-bedroom.jpg", "seurat-grande-jatte.jpg", "cezanne-bay-of-marseille.jpg",
               "gauguin-te-raau-rahi.jpg", "lautrec-moulin-de-la-galette.jpg", "signac-les-andelys.jpg",
               "vangogh-poets-garden.jpg"]


def ssim_gray(a: Image.Image, b: Image.Image) -> float:
    b = b.resize(a.size, Image.Resampling.LANCZOS)
    x = np.asarray(a.convert("L"), dtype=np.float64) / 255
    y = np.asarray(b.convert("L"), dtype=np.float64) / 255
    s = 1.5
    mx, my = gaussian_filter(x, s), gaussian_filter(y, s)
    vx = gaussian_filter(x * x, s) - mx ** 2
    vy = gaussian_filter(y * y, s) - my ** 2
    cxy = gaussian_filter(x * y, s) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return float(m.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()
    policy = read_policy()
    if "enhancement" not in policy or "multipliers" not in policy.get("enhancement", {}):
        raise SystemExit("Freeze baseline (06 --freeze) and enhancement (09 --freeze) first.")
    photos = images_in(FINAL_DIR)
    if len(photos) < 20:
        print(f"WARNING: {len(photos)} photos in {FINAL_DIR}; the assignment asks for 20.")
    pairs_csv = FINAL_DIR / "pairs.csv"
    if not pairs_csv.exists():
        with open(pairs_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["photo", "painting"])
            for i, p in enumerate(photos):
                w.writerow([p.name, EVAL_STYLES[i % len(EVAL_STYLES)]])
        print(f"wrote default pairing {pairs_csv}")
    pairs = pd.read_csv(pairs_csv)
    if pairs["painting"].nunique() < 5:
        raise SystemExit("Use at least 5 different paintings across the 20 pairs.")

    b = policy["baseline"]
    cfg = StyleConfig(size=b["size"], steps=b["steps"], content_weight=b["content_weight"],
                      style_weight=b["style_weight"], content_layer=b["content_layer"],
                      style_layer_weights=b["style_layer_weights"], init=b.get("init", "content"),
                      tv_weight=b.get("tv_weight", 0.0))
    e = policy["enhancement"]
    ms = candidate_multipliers(e["multipliers"])
    st = GatysStyleTransfer(pretrained=not args.no_pretrained)
    sc = Scorers(CKPT / "artist_classifier.pt", CKPT / "analyzer_final.pt", st.device)
    out = OUT / "final"
    (out / "blind").mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)

    rows, sheet_rows, sheet_labels, key = [], [], [], []
    for k, r in enumerate(pairs.itertuples(), 1):
        content, style = open_rgb(FINAL_DIR / r.photo), open_rgb(STYLES / r.painting)
        artist = ARTIST_OF[r.painting]
        res = enhance(st, sc, content, style, artist, cfg, ms, e["delta"])
        base, enh = res["baseline_result"], res
        target = sc.class_index(artist)
        for name, img, run in (("baseline", base["image"], base), ("enhanced", enh["image"], enh)):
            lo = st.losses(img, content, style, cfg)
            rows.append({"pair": k, "photo": r.photo, "painting": r.painting, "artist": artist, "method": name,
                         "artist_prob": float(sc.artist_probs([img])[0, target]),
                         "content_sim": float(sc.content_similarity([img], content)[0]),
                         "style_loss": lo["style_loss"], "content_loss": lo["content_loss"],
                         "ssim": ssim_gray(content.resize(img.size), img),
                         "seconds": base["seconds"] if name == "baseline" else res["seconds"],
                         "chosen_multiplier": 1.0 if name == "baseline" else res["chosen_multiplier"]})
            img.save(out / f"pair{k:02d}_{name}.png")
        sheet_rows.append([content, style, base["image"], enh["image"]])
        sheet_labels.append(f"{k:02d} {r.photo[:14]}\n{artist.split()[-1]} x{res['chosen_multiplier']:g}")
        contact_sheet([[content, style, base["image"], enh["image"]]],
                      [f"{k:02d}\nx{res['chosen_multiplier']:g}"],
                      ["photo", f"painting ({artist.split()[-1]})", "baseline", "enhanced"],
                      out / f"appendix_{k:02d}.jpg", cell=360, title=f"Pair {k}: {r.photo} + {r.painting}")
        a_is_base = rng.random() < 0.5
        A, B = (base["image"], enh["image"]) if a_is_base else (enh["image"], base["image"])
        contact_sheet([[content, style, A, B]], [f"{k:02d}"], ["photo", "painting", "A", "B"],
                      out / "blind" / f"{k:02d}.jpg", cell=360)
        key.append({"pair": k, "A": "baseline" if a_is_base else "enhanced",
                    "B": "enhanced" if a_is_base else "baseline"})
        print(f"[{k:02d}] {r.photo:22s} {artist:26s} chose x{res['chosen_multiplier']:g}  "
              f"p {res['baseline_artist_prob']:.2f}->{res['artist_prob']:.2f}  "
              f"cos {res['baseline_content_sim']:.2f}->{res['content_sim']:.2f}  {res['seconds']:.0f}s")

    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(key).to_csv(out / "blind_key.csv", index=False)
    pd.DataFrame({"pair": range(1, len(key) + 1), "preferred (A/B/same)": "", "content_ok_A": "",
                  "content_ok_B": "", "notes": ""}).to_csv(out / "votes_template.csv", index=False)
    contact_sheet(sheet_rows, sheet_labels, ["photo", "painting", "baseline", "enhanced"],
                  out / "all_pairs_sheet.jpg", cell=230, title="Final evaluation: baseline vs enhanced")

    piv = df.pivot_table(index="method", values=["artist_prob", "content_sim", "style_loss", "content_loss",
                                                 "ssim", "seconds"], aggfunc="mean")
    wide = df.pivot(index="pair", columns="method")
    changed = (wide["chosen_multiplier"]["enhanced"] != 1.0)
    lines = ["| Method | artist prob | content sim | style loss (lower = closer) | SSIM | sec/image |",
             "|---|---|---|---|---|---|"]
    for mth in ("baseline", "enhanced"):
        p = piv.loc[mth]
        lines.append(f"| {mth} | {p.artist_prob:.3f} | {p.content_sim:.3f} | {p.style_loss:.3g} | "
                     f"{p.ssim:.3f} | {p.seconds:.1f} |")
    lines += ["", f"Enhancement changed the output on {int(changed.sum())}/{len(changed)} pairs; "
                  f"chosen multipliers: {wide['chosen_multiplier']['enhanced'].value_counts().to_dict()}",
              f"Extra computation: {piv.loc['enhanced'].seconds / piv.loc['baseline'].seconds:.1f}x the baseline time "
              f"({len(ms)} candidates: {ms}).",
              f"Paintings used: {pairs['painting'].nunique()}; resolution {cfg.size}px long side for both methods.",
              "Remember: artist prob and content sim are the selection signals; use the images and the blind "
              "votes to judge quality."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "frozen_policy_used.json").write_text(json.dumps(policy, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
