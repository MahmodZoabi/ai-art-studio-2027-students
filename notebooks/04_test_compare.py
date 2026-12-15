"""Part 1, step 4: baseline vs fine-tuned on the held-out test set.

Both models were selected on validation only. This script is the single
look at the test set. It reports accuracy, macro-F1 (the classes are roughly
balanced, macro-F1 also shows weak breeds), top-5 accuracy, species accuracy
derived from the breed prediction, an exact McNemar test on the paired
predictions, per-breed F1 and the most confused breed pairs.

It then promotes the model with the higher VALIDATION accuracy to
student/checkpoints/analyzer_final.pt, which the app loads.

Outputs
  outputs/part1/test_comparison.json / .md
  outputs/part1/per_class_f1.png, confusion_finetuned.png
  W&B run "test-comparison"

Run from the repository root:
  python notebooks/04_test_compare.py
"""

from __future__ import annotations

import argparse
import shutil

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from part1_common import (CKPT, OUT, add_common_args, compute_metrics, confused_pairs,
                          eval_checkpoint, load_data, mcnemar, wandb_init, write_json)

MODELS = {"baseline": CKPT / "analyzer_baseline.pt", "finetuned": CKPT / "analyzer_finetuned.pt"}


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    df, meta = load_data()
    classes, soc = meta["classes"], meta["species_of_class"]

    res, cks = {}, {}
    for name, path in MODELS.items():
        pred, ck = eval_checkpoint(path, df, "test", args.workers)
        res[name], cks[name] = compute_metrics(pred, soc, "flat"), ck
    y = res["baseline"]["y"]
    correct = {n: r["yhat"] == y for n, r in res.items()}
    per_class = {n: f1_score(y, r["yhat"], average=None, labels=range(len(classes)))
                 for n, r in res.items()}

    summary = {
        "test_size": int(len(y)),
        "models": {n: {"test": res[n]["metrics"], "val_acc": cks[n]["best"]["val_acc"],
                       "config": cks[n]["config"], "params": cks[n]["params"],
                       "train_seconds": cks[n]["train_seconds"]} for n in res},
        "mcnemar_finetuned_vs_baseline": mcnemar(correct["finetuned"], correct["baseline"]),
        "per_class_f1": {c: {n: float(per_class[n][i]) for n in res} for i, c in enumerate(classes)},
        "confused_pairs": {n: confused_pairs(y, r["yhat"], classes) for n, r in res.items()},
    }
    final = max(res, key=lambda n: cks[n]["best"]["val_acc"])
    summary["promoted_to_final"] = final
    shutil.copy(MODELS[final], CKPT / "analyzer_final.pt")
    write_json(OUT / "test_comparison.json", summary)

    # Markdown table for the report.
    lines = ["| Model | Trainable params | Val acc | Test acc | Test macro-F1 | Test top-5 | Species acc |",
             "|---|---|---|---|---|---|---|"]
    for n in res:
        m = res[n]["metrics"]
        lines.append(f"| {n} | {cks[n]['params']['trainable']:,} | {cks[n]['best']['val_acc']:.4f} | "
                     f"{m['acc']:.4f} | {m['macro_f1']:.4f} | {m['top5_acc']:.4f} | "
                     f"{m['species_acc_from_breed']:.4f} |")
    mc = summary["mcnemar_finetuned_vs_baseline"]
    lines += ["", f"McNemar (exact): fine-tuned only correct {mc['a_only_correct']}, "
                  f"baseline only correct {mc['b_only_correct']}, p = {mc['p_value']:.2e}",
              "", "Most confused pairs (fine-tuned):"]
    lines += [f"- {p['a']} / {p['b']}: {p['errors']}" for p in summary["confused_pairs"]["finetuned"]]
    (OUT / "test_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = np.argsort(per_class["finetuned"])
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - 0.2, per_class["baseline"][order], 0.4, label="frozen baseline")
    ax.bar(x + 0.2, per_class["finetuned"][order], 0.4, label="fine-tuned")
    ax.set_xticks(x, [classes[i] for i in order], rotation=90)
    ax.set_ylabel("test F1")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Per-breed test F1")
    plt.tight_layout()
    plt.savefig(OUT / "per_class_f1.png", dpi=150)
    plt.close()

    cm = confusion_matrix(y, res["finetuned"]["yhat"], labels=range(len(classes)), normalize="true")
    fig, ax = plt.subplots(figsize=(12, 11))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Fine-tuned model, test confusion matrix (row-normalised)")
    fig.colorbar(im, fraction=0.046)
    plt.tight_layout()
    plt.savefig(OUT / "confusion_finetuned.png", dpi=150)
    plt.close()

    run = wandb_init({"split": "test"}, "test-comparison", "evaluation", args.wandb, job_type="eval")
    if args.wandb != "disabled":
        import wandb
        table = wandb.Table(columns=["model", "test_acc", "test_macro_f1", "test_top5", "val_acc"])
        for n in res:
            m = res[n]["metrics"]
            table.add_data(n, m["acc"], m["macro_f1"], m["top5_acc"], cks[n]["best"]["val_acc"])
        run.log({"test_comparison": table,
                 "per_class_f1": wandb.Image(str(OUT / "per_class_f1.png")),
                 "confusion_finetuned": wandb.Image(str(OUT / "confusion_finetuned.png"))})
    run.finish()
    print(f"\nPromoted '{final}' (higher val acc) to {CKPT / 'analyzer_final.pt'}")


if __name__ == "__main__":
    main()
