"""Part 2, step 8: train the artist classifier used by the enhancement.

Task: given an image, which of the 9 gallery artists painted it, or is it a
plain photograph (10 classes). Model: ImageNet ResNet-18 with the last two
blocks fine-tuned (the recipe that won in Part 1), same training loop and
W&B logging as Part 1. A small learning-rate sweep is chosen on validation;
the test split is evaluated once.

Outputs
  student/checkpoints/artist_classifier.pt
  outputs/part2/artist_classifier.json / .md, artist_confusion.png
  W&B group "artist-classifier"

Run from the repository root:  python notebooks/08_artist_classifier.py
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

import part2_common  # noqa: F401  (sets sys.path)
from part1_common import (DATA, add_common_args, compute_metrics, get_device, make_loader, predict,
                          save_checkpoint, train_model, write_json)
from part2_common import CKPT, OUT


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--lrs", type=float, nargs="+", default=[3e-4, 1e-3])
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()

    df = pd.read_csv(DATA / "artists_splits.csv")
    meta = json.loads((DATA / "artists_meta.json").read_text())
    best = None
    sweep = []
    for lr in args.lrs:
        cfg = {"unfreeze_blocks": 2, "lr": lr, "backbone_lr_mult": 0.5, "batch_size": 32,
               "weight_decay": 1e-4, "epochs": args.epochs, "label_smoothing": 0.1, "dropout": 0.2,
               "hierarchical": False, "seed": 42, "pretrained": not args.no_pretrained}
        res = train_model(cfg, df, meta, run_name=f"artist-lr{lr:g}", group="artist-classifier",
                          wandb_mode=args.wandb, num_workers=args.workers)
        sweep.append({"lr": lr, **res["best"]})
        if best is None or res["best"]["val_acc"] > best["best"]["val_acc"]:
            best = res
    path = CKPT / "artist_classifier.pt"
    save_checkpoint(path, best, meta, "artist classifier (9 artists + Photograph)")

    device = get_device()
    model = best["model"].to(device).eval()
    classes = meta["classes"]
    out = {}
    for split in ("val", "test"):
        pred = predict(model, make_loader(df, split, train=False, batch_size=64, num_workers=args.workers), device)
        m = compute_metrics(pred, meta["species_of_class"], "flat")
        out[split] = {"acc": m["metrics"]["acc"], "macro_f1": m["metrics"]["macro_f1"],
                      "top5_acc": m["metrics"]["top5_acc"], "n": m["metrics"]["n"],
                      "per_class_f1": dict(zip(classes, f1_score(m["y"], m["yhat"], average=None, zero_division=0,
                                                                labels=range(len(classes))).tolist()))}
        if split == "test":
            cm = confusion_matrix(m["y"], m["yhat"], labels=range(len(classes)))
    write_json(OUT / "artist_classifier.json", {"sweep": sweep, "chosen_lr": best["cfg"]["lr"],
                                                "config": best["cfg"], **out, "counts": meta["counts"]})
    lines = ["| Split | n | Accuracy | Macro-F1 |", "|---|---|---|---|"]
    for s in ("val", "test"):
        lines.append(f"| {s} | {out[s]['n']} | {out[s]['acc']:.4f} | {out[s]['macro_f1']:.4f} |")
    lines += ["", "| Class | test F1 | train / val / test images |", "|---|---|---|"]
    for c in classes:
        k = meta["counts"][c]
        lines.append(f"| {c} | {out['test']['per_class_f1'][c]:.3f} | {k.get('train', 0)} / {k.get('val', 0)} / {k.get('test', 0)} |")
    (OUT / "artist_classifier.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    short = [c.split()[-1] for c in classes]
    ax.set_xticks(range(len(classes)), short, rotation=60)
    ax.set_yticks(range(len(classes)), short)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Artist classifier, test confusion matrix")
    plt.tight_layout()
    plt.savefig(OUT / "artist_confusion.png", dpi=150)


if __name__ == "__main__":
    main()
