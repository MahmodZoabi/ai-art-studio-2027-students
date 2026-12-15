"""Part 1, step 5: analyzer extension = hierarchical (species -> breed) classification,
with a fine-grained analysis of the hardest breed pairs.

Approach
  One shared ResNet-18 backbone, two heads: species (cat/dog) and breed (37).
  Loss = CE(breed) + species_weight * CE(species).
  Inference ("joint"): p(breed | x) * p(species(breed) | x), renormalised,
  so the two levels can never contradict each other.

Baseline
  The flat fine-tuned model from step 3 (breed head only; its species is read
  off the predicted breed). The hierarchical model is trained with exactly
  the same hyperparameters, epochs and seed, so the only change is the
  species head and its loss.

Evaluation (each level separately, as the assignment asks)
  breed: accuracy, macro-F1, top-5
  species: accuracy of the species head and of species derived from the breed
  consistency: how often the raw heads agree before joint inference
  cross-species share: of the breed errors, how many are the wrong species
  fine-grained: the 5 most confused breed pairs, chosen on VALIDATION from the
  flat model's errors, then pairwise accuracy on TEST images of those breeds
  (is the true breed scored above its confusable partner?) for both models

The final app model is whichever of flat / hierarchical has the higher
validation breed accuracy.

Outputs
  student/checkpoints/analyzer_hier.pt (and analyzer_final.pt if it wins on val)
  outputs/part1/hierarchical.json / .md
  W&B groups "hierarchical" and "evaluation"

Run from the repository root:
  python notebooks/05_hierarchical.py
"""

from __future__ import annotations

import argparse
import shutil

import numpy as np

from part1_common import (CKPT, OUT, add_common_args, compute_metrics, confused_pairs,
                          eval_checkpoint, load_ckpt_meta, load_data, mcnemar,
                          save_checkpoint, train_model, wandb_init, write_json)

FLAT = CKPT / "analyzer_finetuned.pt"
HIER = CKPT / "analyzer_hier.pt"
FINAL = CKPT / "analyzer_final.pt"


def pair_accuracy(pred: dict, probs, pairs: list[dict]) -> list[dict]:
    """For test images of breed a or b: is the true breed scored above the other one?"""
    y = pred["y"].numpy()
    p = probs.numpy()
    out = []
    for pr in pairs:
        a, b = pr["a_idx"], pr["b_idx"]
        mask = (y == a) | (y == b)
        if not mask.any():
            continue
        other = np.where(y[mask] == a, b, a)
        right = p[mask, y[mask]] > p[mask, other]
        out.append({"pair": f"{pr['a']} / {pr['b']}", "n": int(mask.sum()),
                    "pairwise_acc": float(right.mean())})
    return out


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--species-weight", type=float, default=0.5)
    ap.add_argument("--skip-train", action="store_true", help="reuse an existing analyzer_hier.pt")
    args = ap.parse_args()

    df, meta = load_data()
    classes, soc = meta["classes"], meta["species_of_class"]
    if not FLAT.exists():
        raise SystemExit("Run 03_finetune_optuna.py first.")

    if not args.skip_train:
        cfg = dict(load_ckpt_meta(FLAT)["config"])
        cfg.update({"hierarchical": True, "species_weight": args.species_weight,
                    "pretrained": not args.no_pretrained})
        res = train_model(cfg, df, meta, run_name="hierarchical", group="hierarchical",
                          wandb_mode=args.wandb, num_workers=args.workers)
        save_checkpoint(HIER, res, meta, f"hierarchical (species_weight {args.species_weight})")

    out = {}
    for split in ("val", "test"):
        flat_pred, flat_ck = eval_checkpoint(FLAT, df, split, args.workers)
        hier_pred, hier_ck = eval_checkpoint(HIER, df, split, args.workers)
        out[split] = {
            "flat": compute_metrics(flat_pred, soc, "flat"),
            "hier_heads": compute_metrics(hier_pred, soc, "flat"),   # breed head alone
            "hier_joint": compute_metrics(hier_pred, soc, "joint"),
            "_preds": (flat_pred, hier_pred),
        }

    # Hard pairs from the flat model's VALIDATION errors; scored on TEST.
    v = out["val"]["flat"]
    hard = confused_pairs(v["y"], v["yhat"], classes, k=5)
    flat_test, hier_test = out["test"]["_preds"]
    fine = {"pairs_chosen_on": "validation errors of the flat model",
            "flat": pair_accuracy(flat_test, out["test"]["flat"]["probs"], hard),
            "hier_joint": pair_accuracy(hier_test, out["test"]["hier_joint"]["probs"], hard)}

    y = out["test"]["flat"]["y"]
    summary = {
        "species_weight": args.species_weight,
        "val": {k: r["metrics"] for k, r in out["val"].items() if not k.startswith("_")},
        "test": {k: r["metrics"] for k, r in out["test"].items() if not k.startswith("_")},
        "mcnemar_test_hier_joint_vs_flat": mcnemar(out["test"]["hier_joint"]["yhat"] == y,
                                                   out["test"]["flat"]["yhat"] == y),
        "fine_grained": fine,
        "extra_params": int(load_ckpt_meta(HIER)["params"]["total"] - load_ckpt_meta(FLAT)["params"]["total"]),
    }
    final_val = load_ckpt_meta(FINAL)["best"]["val_acc"] if FINAL.exists() else -1
    hier_val = summary["val"]["hier_joint"]["acc"]
    summary["promoted_to_final"] = hier_val > final_val
    if summary["promoted_to_final"]:
        shutil.copy(HIER, FINAL)
    write_json(OUT / "hierarchical.json", summary)

    rows = ["| Model (test) | Breed acc | Breed macro-F1 | Species acc (head) | Species acc (from breed) "
            "| Head consistency | Cross-species share of errors |", "|---|---|---|---|---|---|---|"]
    for k, m in summary["test"].items():
        rows.append(f"| {k} | {m['acc']:.4f} | {m['macro_f1']:.4f} | "
                    f"{m.get('species_acc_head', float('nan')):.4f} | {m['species_acc_from_breed']:.4f} | "
                    f"{m.get('head_consistency', float('nan')):.4f} | {m['cross_species_error_share']:.3f} |")
    rows += ["", "Fine-grained pairs (pairs picked on val, pairwise accuracy on test):",
             "| Pair | n | Flat | Hierarchical |", "|---|---|---|---|"]
    for f, h in zip(fine["flat"], fine["hier_joint"]):
        rows.append(f"| {f['pair']} | {f['n']} | {f['pairwise_acc']:.3f} | {h['pairwise_acc']:.3f} |")
    mc = summary["mcnemar_test_hier_joint_vs_flat"]
    rows += ["", f"McNemar: hierarchical only correct {mc['a_only_correct']}, flat only correct "
                 f"{mc['b_only_correct']}, p = {mc['p_value']:.3f}",
             f"Val breed acc: flat {summary['val']['flat']['acc']:.4f}, hierarchical {hier_val:.4f} -> "
             f"{'hierarchical' if summary['promoted_to_final'] else 'kept current'} as the app model"]
    (OUT / "hierarchical.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))

    run = wandb_init({"species_weight": args.species_weight}, "hierarchical-eval", "evaluation",
                     args.wandb, job_type="eval")
    run.log({f"test/{k}/{mk}": mv for k, m in summary["test"].items() for mk, mv in m.items()})
    run.finish()


if __name__ == "__main__":
    main()
