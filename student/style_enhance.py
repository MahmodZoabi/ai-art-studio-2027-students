"""Classifier-guided enhancement of the Gatys baseline (Part 2).

Idea: the best style strength depends on the photo and the painting. For each
input we run the frozen baseline plus a few candidates with the style weight
scaled up and down, and rank the outputs automatically:

  style score    = artist classifier's probability that the output was painted
                   by the target painting's artist (classes: 9 gallery artists
                   + "Photograph", so an under-stylised output scores low)
  content score  = cosine similarity between Part 1 analyzer features of the
                   output and of the original photo (is the subject still there?)

  rule: among candidates whose content score >= baseline's content score - delta,
        keep the one with the highest style score (ties -> the baseline).

Everything except the per-image choice among candidates (multipliers, delta,
the classifier, the baseline settings) is fixed during development.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from analyzer_model import eval_transform, load_analyzer
from style_transfer import GatysStyleTransfer, StyleConfig


def candidate_multipliers(base: list[float], trials: int | None = None) -> list[float]:
    """The frozen multipliers, or `trials` values spaced evenly in log scale over
    the same range. 1.0 (the baseline itself) is always included."""
    if not trials or trials == len(base):
        ms = list(base)
    else:
        lo, hi = min(base), max(base)
        ms = list(np.geomspace(lo, hi, trials)) if trials > 1 else [1.0]
        # the candidate closest to 1 becomes exactly the baseline, so `trials` runs are made
        ms[int(np.argmin([abs(np.log(m)) for m in ms]))] = 1.0
    ms = sorted({round(float(m), 4) for m in ms} | {1.0})
    return ms


class Scorers:
    def __init__(self, artist_ckpt, analyzer_ckpt, device):
        self.device = device
        self.artist_model, self.artist_meta = load_analyzer(artist_ckpt, device)
        self.analyzer, _ = load_analyzer(analyzer_ckpt, device)
        self.tf = eval_transform(224)
        self.classes = self.artist_meta["classes"]

    def _batch(self, images):
        return torch.stack([self.tf(im.convert("RGB")) for im in images]).to(self.device)

    @torch.no_grad()
    def artist_probs(self, images: list[Image.Image]) -> np.ndarray:
        return self.artist_model(self._batch(images))["breed"].softmax(1).cpu().numpy()

    @torch.no_grad()
    def content_similarity(self, images: list[Image.Image], content: Image.Image) -> np.ndarray:
        feats = self.analyzer.backbone(self._batch([content, *images]))
        feats = F.normalize(feats, dim=1)
        return (feats[1:] @ feats[0]).cpu().numpy()

    def class_index(self, artist: str) -> int:
        norm = lambda s: s.lower().replace("é", "e").replace("è", "e")
        for i, c in enumerate(self.classes):
            if norm(c) == norm(artist):
                return i
        raise KeyError(f"artist '{artist}' is not a classifier class: {self.classes}")


def enhance(st: GatysStyleTransfer, scorers: Scorers, content: Image.Image, style: Image.Image,
            artist: str, base_cfg: StyleConfig, multipliers: list[float], delta: float,
            progress=None) -> dict:
    t0 = time.time()
    target = scorers.class_index(artist)
    runs = []
    total = len(multipliers) * base_cfg.steps
    for k, m in enumerate(multipliers):
        cfg = replace(base_cfg, style_weight=base_cfg.style_weight * m)
        prog = (lambda s, t, k=k: progress(k * base_cfg.steps + s, total)) if progress else None
        r = st.run(content, style, cfg, progress=prog)
        r["multiplier"] = m
        runs.append(r)
    imgs = [r["image"] for r in runs]
    p = scorers.artist_probs(imgs)[:, target]
    cos = scorers.content_similarity(imgs, content)
    base_i = multipliers.index(1.0)
    floor = cos[base_i] - delta
    allowed = [i for i in range(len(runs)) if cos[i] >= floor]
    best = max(allowed, key=lambda i: (p[i], i == base_i))
    table = [{"multiplier": runs[i]["multiplier"], "style_weight": runs[i]["config"]["style_weight"],
              "artist_prob": float(p[i]), "content_sim": float(cos[i]), "allowed": i in allowed,
              "content_loss": runs[i]["content_loss"], "style_loss": runs[i]["style_loss"]}
             for i in range(len(runs))]
    out = dict(runs[best])
    out.update({"candidates": table, "chosen_multiplier": runs[best]["multiplier"],
                "artist_prob": float(p[best]), "content_sim": float(cos[best]),
                "baseline_artist_prob": float(p[base_i]), "baseline_content_sim": float(cos[base_i]),
                "baseline_result": runs[base_i], "seconds": time.time() - t0,
                "trials": len(multipliers)})
    return out
