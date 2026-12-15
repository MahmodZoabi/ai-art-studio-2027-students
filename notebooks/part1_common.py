"""Shared code for the Part 1 scripts: data, training loop, evaluation, W&B, checkpoints."""

from __future__ import annotations

import copy
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "student"))
from analyzer_model import (IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE,  # noqa: E402
                            SubjectNet, eval_transform, joint_breed_probs)

DATA = REPO / "data"
CKPT = REPO / "student" / "checkpoints"
OUT = REPO / "outputs" / "part1"
SPLITS_CSV = DATA / "pets_splits.csv"
META_JSON = DATA / "pets_meta.json"
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "ai-art-studio-part1")

for d in (CKPT, OUT):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- data

def train_transform(img_size: int = IMG_SIZE) -> T.Compose:
    return T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.2, 0.2, 0.2),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class PetsDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths = [DATA / p for p in df["path"]]
        self.y = df["label_idx"].to_numpy()
        self.s = df["species_idx"].to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), int(self.y[i]), int(self.s[i])


def load_data() -> tuple[pd.DataFrame, dict]:
    if not SPLITS_CSV.exists():
        raise SystemExit("Run notebooks/01_data_split.py first.")
    return pd.read_csv(SPLITS_CSV), json.loads(META_JSON.read_text())


def make_loader(df, split, *, train, batch_size, num_workers=None):
    part = df[df["split"] == split]
    tf = train_transform() if train else eval_transform()
    workers = num_workers if num_workers is not None else min(8, os.cpu_count() or 2)
    return DataLoader(PetsDataset(part, tf), batch_size=batch_size, shuffle=train,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      drop_last=train and len(part) > batch_size,
                      persistent_workers=workers > 0)


# ---------------------------------------------------------------- utils

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_jsonable(obj):
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


class _NoRun:
    """Stands in for a W&B run when logging is off."""
    summary: dict = {}

    def log(self, *a, **k): pass
    def finish(self, *a, **k): pass


def wandb_init(cfg: dict, name: str, group: str, mode: str, job_type: str = "train"):
    if mode == "disabled":
        return _NoRun()
    import wandb
    return wandb.init(project=WANDB_PROJECT, name=name, group=group, job_type=job_type,
                      config=cfg, mode=mode)


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def predict(model, loader, device) -> dict:
    model.eval()
    breed, species, ys, ss = [], [], [], []
    for x, y, s in loader:
        out = model(x.to(device, non_blocking=True))
        breed.append(out["breed"].float().cpu())
        if "species" in out:
            species.append(out["species"].float().cpu())
        ys.append(y)
        ss.append(s)
    return {"breed_logits": torch.cat(breed),
            "species_logits": torch.cat(species) if species else None,
            "y": torch.cat(ys), "s": torch.cat(ss)}


def compute_metrics(pred: dict, species_of_class: list[int], mode: str = "auto") -> dict:
    """mode: 'flat' = breed head only; 'joint' = hierarchical p(breed)*p(species);
    'auto' = joint when the model has a species head."""
    logits, sp_logits = pred["breed_logits"], pred["species_logits"]
    if mode == "auto":
        mode = "joint" if sp_logits is not None else "flat"
    probs = joint_breed_probs(logits, sp_logits, species_of_class) if mode == "joint" \
        else logits.softmax(1)
    y, s = pred["y"].numpy(), pred["s"].numpy()
    yhat = probs.argmax(1).numpy()
    soc = np.asarray(species_of_class)
    top5 = probs.topk(min(5, probs.shape[1]), dim=1).indices.numpy()
    m = {
        "acc": float((yhat == y).mean()),
        "macro_f1": float(f1_score(y, yhat, average="macro")),
        "top5_acc": float((top5 == y[:, None]).any(1).mean()),
        "species_acc_from_breed": float((soc[yhat] == s).mean()),
        "n": int(len(y)),
    }
    if sp_logits is not None:
        shat = sp_logits.argmax(1).numpy()
        m["species_acc_head"] = float((shat == s).mean())
        # Do the two heads agree, before the joint inference forces them to?
        raw_breed = logits.argmax(1).numpy()
        m["head_consistency"] = float((soc[raw_breed] == shat).mean())
    wrong = yhat != y
    m["cross_species_error_share"] = float((soc[yhat[wrong]] != s[wrong]).mean()) if wrong.any() else 0.0
    return {"metrics": m, "probs": probs, "yhat": yhat, "y": y}


# ---------------------------------------------------------------- training

def build_optimizer(model: SubjectNet, cfg: dict):
    """Heads at lr; unfrozen backbone blocks at lr * backbone_lr_mult."""
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    body = [p for p in model.backbone.parameters() if p.requires_grad]
    groups = [{"params": head, "lr": cfg["lr"]}]
    if body:
        groups.append({"params": body, "lr": cfg["lr"] * cfg.get("backbone_lr_mult", 1.0)})
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])


def train_model(cfg: dict, df: pd.DataFrame, meta: dict, *, run_name: str, group: str,
                wandb_mode: str = "online", trial=None, num_workers=None) -> dict:
    """Train one configuration. Keeps the weights of the best validation epoch.

    cfg keys: unfreeze_blocks, lr, backbone_lr_mult, batch_size, weight_decay,
              epochs, label_smoothing, dropout, hierarchical, species_weight,
              seed, pretrained
    """
    import optuna  # only needed for pruning

    seed_everything(cfg.get("seed", 42))
    device = get_device()
    soc = meta["species_of_class"]
    hier = bool(cfg.get("hierarchical", False))
    model = SubjectNet(len(meta["classes"]), num_species=2 if hier else 0,
                       pretrained=cfg.get("pretrained", True), dropout=cfg.get("dropout", 0.0))
    model.set_trainable(cfg["unfreeze_blocks"])
    model.to(device)
    params = model.count_params()

    train_loader = make_loader(df, "train", train=True, batch_size=cfg["batch_size"], num_workers=num_workers)
    val_loader = make_loader(df, "val", train=False, batch_size=128, num_workers=num_workers)
    opt = build_optimizer(model, cfg)
    total_steps = cfg["epochs"] * len(train_loader)
    # Linear warm-up over the first 10% of steps, then cosine decay to 0.
    warmup = max(1, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: (step + 1) / warmup if step < warmup
                                              else 0.5 * (1 + np.cos(np.pi * (step - warmup) / max(1, total_steps - warmup))))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))

    run = wandb_init({**cfg, "params_total": params["total"], "params_trainable": params["trainable"],
                      "device": str(device), "train_size": len(train_loader.dataset),
                      "val_size": len(val_loader.dataset)}, run_name, group, wandb_mode)
    best = {"val_acc": -1.0}
    best_state, history = None, []
    t0 = time.time()
    try:
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            tl, tc, tn, te = 0.0, 0, 0, time.time()
            for x, y, s in train_loader:
                x, y, s = x.to(device, non_blocking=True), y.to(device), s.to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    out = model(x)
                    loss = crit(out["breed"], y)
                    if hier:
                        loss = loss + cfg.get("species_weight", 0.5) * crit(out["species"], s)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tl += loss.item() * len(y)
                tc += (out["breed"].argmax(1) == y).sum().item()
                tn += len(y)
            val_pred = predict(model, val_loader, device)
            val_loss = crit(val_pred["breed_logits"], val_pred["y"]).item()
            vm = compute_metrics(val_pred, soc)["metrics"]
            row = {"epoch": epoch, "train/loss": tl / tn, "train/acc": tc / tn,
                   "val/loss": val_loss, "val/acc": vm["acc"], "val/macro_f1": vm["macro_f1"],
                   "val/top5_acc": vm["top5_acc"], "lr/head": opt.param_groups[0]["lr"],
                   "epoch_seconds": time.time() - te}
            if hier:
                row["val/species_acc_head"] = vm["species_acc_head"]
            history.append(row)
            run.log(row)
            print(f"[{run_name}] ep {epoch:2d}  train {tl / tn:.3f}/{tc / tn:.3f}  "
                  f"val {val_loss:.3f}/{vm['acc']:.4f}  f1 {vm['macro_f1']:.4f}")
            if vm["acc"] > best["val_acc"]:
                best = {"val_acc": vm["acc"], "epoch": epoch, **{f"val_{k}": v for k, v in vm.items()}}
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            if trial is not None:
                trial.report(vm["acc"], epoch)
                if trial.should_prune():
                    run.summary["pruned"] = True
                    raise optuna.TrialPruned()
    finally:
        for k, v in best.items():
            run.summary[f"best/{k}"] = v
        run.finish()
    model.load_state_dict(best_state)
    return {"model": model, "best": best, "history": history, "params": params,
            "train_seconds": time.time() - t0, "cfg": cfg}


def save_checkpoint(path: Path, result: dict, meta: dict, name: str) -> None:
    model = result["model"]
    torch.save({
        "name": name,
        "arch": "resnet18",
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "classes": meta["classes"],
        "species_names": meta["species_names"],
        "species_of_class": meta["species_of_class"],
        "num_species": 2 if model.species_head is not None else 0,
        "dropout": float(model.dropout.p),
        "img_size": IMG_SIZE,
        "unfreeze_blocks": int(model.unfreeze_blocks),
        "config": to_jsonable(result["cfg"]),
        "best": to_jsonable(result["best"]),
        "params": to_jsonable(result["params"]),
        "train_seconds": float(result["train_seconds"]),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, path)
    print(f"saved {path}")


def load_ckpt_meta(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(to_jsonable(obj), indent=2))
    print(f"wrote {path}")


def add_common_args(ap):
    ap.add_argument("--wandb", default="online", choices=["online", "offline", "disabled"])
    ap.add_argument("--workers", type=int, default=None, help="DataLoader workers")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (smoke tests only)")
    return ap


# ---------------------------------------------------------------- test-time helpers

def eval_checkpoint(path: Path, df: pd.DataFrame, split: str, num_workers=None) -> tuple[dict, dict]:
    """Run a saved checkpoint on one split. Returns (raw predictions, checkpoint)."""
    from analyzer_model import load_analyzer
    device = get_device()
    model, ck = load_analyzer(path, device)
    loader = make_loader(df, split, train=False, batch_size=128, num_workers=num_workers)
    return predict(model, loader, device), ck


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar test on paired predictions of the same test images."""
    from scipy.stats import binomtest
    b = int((correct_a & ~correct_b).sum())   # A right, B wrong
    c = int((~correct_a & correct_b).sum())   # A wrong, B right
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"a_only_correct": b, "b_only_correct": c, "p_value": float(p)}


def confused_pairs(y: np.ndarray, yhat: np.ndarray, classes: list[str], k: int = 10) -> list[dict]:
    """Most frequent (true, predicted) mistakes, counted in both directions."""
    from collections import Counter
    cnt = Counter()
    for t, p in zip(y, yhat):
        if t != p:
            cnt[tuple(sorted((int(t), int(p))))] += 1
    return [{"a": classes[a], "b": classes[b], "a_idx": a, "b_idx": b, "errors": n}
            for (a, b), n in cnt.most_common(k)]
