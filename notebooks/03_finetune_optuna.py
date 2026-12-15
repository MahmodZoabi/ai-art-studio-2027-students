"""Part 1, step 3: fine-tuning with an Optuna search.

The last 1 or 2 ResNet blocks are unfrozen and trained with the head.
Optuna (TPE sampler + median pruner) tunes:

  lr                head learning rate                 log-uniform 1e-4 .. 3e-3
  backbone_lr_mult  backbone lr = lr * this            log-uniform 0.03 .. 1.0
  batch_size        32, 64, 128
  weight_decay      log-uniform 1e-5 .. 1e-2
  unfreeze_blocks   1 (layer4) or 2 (layer3 + layer4)
  label_smoothing   0.0 or 0.1

Objective: best validation accuracy over the epochs of a trial. Each trial is
its own W&B run in group "finetune-optuna". The weights of the best trial are
kept, so the final model needs no retraining. The study is stored in
outputs/part1/optuna.db, so an interrupted search resumes where it stopped.

Outputs
  student/checkpoints/analyzer_finetuned.pt
  outputs/part1/finetune_best.json    best params, val metrics, all trials
  outputs/part1/optuna_history.png, optuna_importance.png

Run from the repository root:
  python notebooks/03_finetune_optuna.py --trials 20
"""

from __future__ import annotations

import argparse

import optuna

from part1_common import (CKPT, OUT, add_common_args, load_ckpt_meta, load_data,
                          save_checkpoint, train_model, write_json)

CKPT_PATH = CKPT / "analyzer_finetuned.pt"


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--study", default="finetune-resnet18")
    args = ap.parse_args()

    df, meta = load_data()
    best_so_far = load_ckpt_meta(CKPT_PATH)["best"]["val_acc"] if CKPT_PATH.exists() else -1.0

    def objective(trial: optuna.Trial) -> float:
        nonlocal best_so_far
        cfg = {
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "backbone_lr_mult": trial.suggest_float("backbone_lr_mult", 0.03, 1.0, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
            "unfreeze_blocks": trial.suggest_categorical("unfreeze_blocks", [1, 2]),
            "label_smoothing": trial.suggest_categorical("label_smoothing", [0.0, 0.1]),
            "epochs": args.epochs, "dropout": 0.0, "hierarchical": False,
            "seed": args.seed, "pretrained": not args.no_pretrained,
        }
        res = train_model(cfg, df, meta, run_name=f"trial-{trial.number:03d}",
                          group="finetune-optuna", wandb_mode=args.wandb, trial=trial,
                          num_workers=args.workers)
        acc = res["best"]["val_acc"]
        trial.set_user_attr("best_epoch", res["best"]["epoch"])
        trial.set_user_attr("val_macro_f1", res["best"]["val_macro_f1"])
        trial.set_user_attr("train_seconds", res["train_seconds"])
        if acc > best_so_far:
            best_so_far = acc
            save_checkpoint(CKPT_PATH, res, meta, f"fine-tuned (Optuna trial {trial.number})")
            write_json(OUT / "finetune_best_history.json", res["history"])
        return acc

    study = optuna.create_study(
        study_name=args.study, direction="maximize",
        storage=f"sqlite:///{OUT / 'optuna.db'}", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3))
    done = len([t for t in study.trials if t.state.is_finished()])
    study.optimize(objective, n_trials=max(0, args.trials - done))

    trials = [{"number": t.number, "state": t.state.name, "value": t.value, **t.params,
               **t.user_attrs} for t in study.trials]
    ck = load_ckpt_meta(CKPT_PATH)
    write_json(OUT / "finetune_best.json", {
        "best_trial": study.best_trial.number, "best_params": study.best_params,
        "best_val_acc": study.best_value, "checkpoint_config": ck["config"],
        "checkpoint_val": ck["best"], "params": ck["params"],
        "search_space": {"lr": "log-uniform 1e-4..3e-3",
                         "backbone_lr_mult": "log-uniform 0.03..1.0",
                         "batch_size": [32, 64, 128],
                         "weight_decay": "log-uniform 1e-5..1e-2",
                         "unfreeze_blocks": [1, 2], "label_smoothing": [0.0, 0.1]},
        "epochs_per_trial": args.epochs, "trials": trials})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from optuna.visualization import matplotlib as ovm
    for fn, name in ((ovm.plot_optimization_history, "optuna_history.png"),
                     (ovm.plot_param_importances, "optuna_importance.png")):
        try:
            fn(study)
            plt.gcf().set_size_inches(8, 5)
            plt.tight_layout()
            plt.savefig(OUT / name, dpi=150)
            plt.close("all")
        except Exception as e:  # importances need a few finished trials
            print(f"skipped {name}: {e}")
    print(f"\nBest trial {study.best_trial.number}: val acc {study.best_value:.4f}  {study.best_params}")


if __name__ == "__main__":
    main()
