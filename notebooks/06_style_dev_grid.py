"""Part 2, step 6: tune the Gatys baseline by visual inspection on the development set.

Stage "weights": every dev pair at 5 style weights (content weight 1):
  python notebooks/06_style_dev_grid.py --stage weights
  -> outputs/part2/dev/weights_sheet.jpg  (look at it, pick the style weight)

Stage "variants": around the style weight you picked, change one thing at a time:
  content layer conv3_2 instead of conv4_2, shallow / deep style layers,
  noise initialisation, 150 and 500 steps.
  python notebooks/06_style_dev_grid.py --stage variants --sw 1e5
  -> outputs/part2/dev/variants_sheet.jpg

Freeze the shared baseline (writes student/checkpoints/style_policy.json):
  python notebooks/06_style_dev_grid.py --freeze --sw 1e5 [--layers default] [--steps 300] ...

Judge each cell on: is the subject still recognisable, is the painting's style
clearly there, are there distracting artifacts. Losses and run times for every
cell are saved to outputs/part2/dev/<stage>_log.json for the report.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

from part2_common import (OUT, contact_sheet, dev_pairs, open_rgb, read_policy, write_policy)
from style_transfer import DEFAULT_STYLE_LAYERS, GatysStyleTransfer, StyleConfig

LAYER_SETS = {
    "default": DEFAULT_STYLE_LAYERS,                                   # conv1_1 .. conv5_1
    "shallow": {"conv1_1": 1 / 3, "conv2_1": 1 / 3, "conv3_1": 1 / 3},  # fine texture, colour
    "deep": {"conv3_1": 1 / 3, "conv4_1": 1 / 3, "conv5_1": 1 / 3},     # larger patterns
}
WEIGHTS = [1e3, 1e4, 1e5, 1e6, 1e7]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["weights", "variants"])
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--sw", type=float, default=1e5, help="style weight (content weight stays 1)")
    ap.add_argument("--cw", type=float, default=1.0)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--content-layer", default="conv4_2")
    ap.add_argument("--layers", choices=list(LAYER_SETS), default="default")
    ap.add_argument("--init", choices=["content", "noise"], default="content")
    ap.add_argument("--no-pretrained", action="store_true", help="smoke tests only")
    args = ap.parse_args()

    base = StyleConfig(size=args.size, steps=args.steps, content_weight=args.cw, style_weight=args.sw,
                       content_layer=args.content_layer, style_layer_weights=dict(LAYER_SETS[args.layers]),
                       init=args.init)
    if args.freeze:
        policy = read_policy()
        policy["status"] = "baseline frozen"
        policy["baseline"] = {**base.to_dict(), "chosen_by": "visual inspection of the dev set (06)"}
        write_policy(policy)
        return
    if not args.stage:
        raise SystemExit("choose --stage weights|variants or --freeze")

    pairs = dev_pairs()
    st = GatysStyleTransfer(pretrained=not args.no_pretrained)
    out_dir = OUT / "dev" / args.stage
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "weights":
        settings = [(f"sw={w:.0e}", replace(base, style_weight=w)) for w in WEIGHTS]
    else:
        settings = [
            (f"baseline sw={args.sw:.0e}", base),
            ("content conv3_2", replace(base, content_layer="conv3_2")),
            ("style shallow", replace(base, style_layer_weights=dict(LAYER_SETS["shallow"]))),
            ("style deep", replace(base, style_layer_weights=dict(LAYER_SETS["deep"]))),
            ("init noise", replace(base, init="noise")),
            ("150 steps", replace(base, steps=150)),
            ("500 steps", replace(base, steps=500)),
        ]

    rows, labels, log = [], [], []
    for photo, painting in pairs:
        content, style = open_rgb(photo), open_rgb(painting)
        row = [content, style]
        for name, cfg in settings:
            r = st.run(content, style, cfg)
            row.append(r["image"])
            fname = f"{photo.stem}__{painting.stem}__{name.replace(' ', '_').replace('=', '')}.png"
            r["image"].save(out_dir / fname)
            log.append({"photo": photo.name, "painting": painting.name, "setting": name,
                        "content_loss": r["content_loss"], "style_loss": r["style_loss"],
                        "seconds": r["seconds"], "config": r["config"]})
            print(f"{photo.name:25s} {painting.stem:30s} {name:20s} c={r['content_loss']:.3g} "
                  f"s={r['style_loss']:.3g} {r['seconds']:.1f}s")
        rows.append(row)
        labels.append(f"{photo.stem[:18]}\n{painting.stem[:18]}")
    contact_sheet(rows, labels, ["photo", "painting"] + [n for n, _ in settings],
                  OUT / "dev" / f"{args.stage}_sheet.jpg",
                  title=f"Dev set, stage '{args.stage}' (size {args.size}, {args.steps} L-BFGS steps, cw {args.cw})")
    (OUT / "dev" / f"{args.stage}_log.json").write_text(json.dumps(log, indent=2))
    secs = [x["seconds"] for x in log]
    print(f"\n{len(log)} runs, {sum(secs) / len(secs):.1f}s per run on average")


if __name__ == "__main__":
    main()
