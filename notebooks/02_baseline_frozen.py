"""Part 1, step 2: frozen-backbone baseline.

ImageNet ResNet-18 with every backbone weight frozen (BatchNorm statistics
included); only the 37-way linear head trains. To keep the comparison with
fine-tuning fair, the head's learning rate gets a small sweep too, and the
best value is picked on the validation set.

Outputs
  student/checkpoints/analyzer_baseline.pt
  outputs/part1/baseline_val.json      every sweep run, the chosen one, val metrics
  W&B group "baseline-frozen"          curves for each run

Run from the repository root:
  python notebooks/02_baseline_frozen.py
"""

from __future__ import annotations

import argparse

from part1_common import (CKPT, OUT, add_common_args, load_data, save_checkpoint,
                          train_model, write_json)


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--lrs", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df, meta = load_data()
    runs, best = [], None
    for lr in args.lrs:
        cfg = {"unfreeze_blocks": 0, "lr": lr, "backbone_lr_mult": 0.0,
               "batch_size": args.batch_size, "weight_decay": 1e-4, "epochs": args.epochs,
               "label_smoothing": 0.0, "dropout": 0.0, "hierarchical": False,
               "seed": args.seed, "pretrained": not args.no_pretrained}
        res = train_model(cfg, df, meta, run_name=f"baseline-lr{lr:g}", group="baseline-frozen",
                          wandb_mode=args.wandb, num_workers=args.workers)
        runs.append({"lr": lr, **res["best"], "train_seconds": res["train_seconds"]})
        if best is None or res["best"]["val_acc"] > best["best"]["val_acc"]:
            best = res
    save_checkpoint(CKPT / "analyzer_baseline.pt", best, meta, "frozen-backbone baseline")
    write_json(OUT / "baseline_val.json", {
        "chosen_lr": best["cfg"]["lr"], "chosen_val": best["best"], "params": best["params"],
        "sweep": runs, "history": best["history"]})
    acc = best["best"]["val_acc"]
    print(f"\nBaseline val acc {acc:.4f} (lr {best['cfg']['lr']:g})")
    if acc > 0.95:
        print("WARNING: baseline is near perfect on validation. The assignment says to pick a "
              "harder dataset/task (for example CUB-200) before fine-tuning.")


if __name__ == "__main__":
    main()
