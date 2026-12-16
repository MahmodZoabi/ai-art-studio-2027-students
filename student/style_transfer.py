"""Gatys et al. neural style transfer (Part 2), shared by engine.py and notebooks/.

- Backbone: ImageNet VGG-19 `features`, frozen (requires_grad False, eval mode).
- Activations are read with PyTorch forward hooks on the ReLU after each named
  conv layer ("conv4_2" means the ReLU output of conv4_2, as in the paper).
- Content loss: MSE between the generated and the content feature maps.
- Style loss: sum over style layers of w_l * MSE between Gram matrices,
  G = F F^T / (C * H * W).
- The generated image itself is the only thing optimised (L-BFGS), in pixel
  space [0, 1], clamped after every step.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.transforms import functional as TF

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

DEFAULT_CONTENT_LAYER = "conv4_2"
DEFAULT_STYLE_LAYERS = {"conv1_1": 0.2, "conv2_1": 0.2, "conv3_1": 0.2, "conv4_1": 0.2, "conv5_1": 0.2}


@dataclass
class StyleConfig:
    size: int = 384                       # long side of the output, in pixels
    steps: int = 300                      # L-BFGS iterations
    content_weight: float = 1.0
    style_weight: float = 1e5
    content_layer: str = DEFAULT_CONTENT_LAYER
    style_layer_weights: dict = field(default_factory=lambda: dict(DEFAULT_STYLE_LAYERS))
    init: str = "content"                 # "content" or "noise"
    tv_weight: float = 0.0                # optional total-variation smoothing
    seed: int = 0

    def to_dict(self) -> dict:
        return {"size": self.size, "steps": self.steps, "content_weight": self.content_weight,
                "style_weight": self.style_weight, "content_layer": self.content_layer,
                "style_layer_weights": dict(self.style_layer_weights), "init": self.init,
                "tv_weight": self.tv_weight, "optimizer": "L-BFGS"}


def _named_vgg_layers(features: nn.Sequential) -> dict[str, int]:
    """Map 'conv{block}_{i}' to the index of the ReLU that follows that conv."""
    names, block, conv = {}, 1, 0
    for idx, layer in enumerate(features):
        if isinstance(layer, nn.Conv2d):
            conv += 1
        elif isinstance(layer, nn.ReLU):
            names[f"conv{block}_{conv}"] = idx
        elif isinstance(layer, nn.MaxPool2d):
            block, conv = block + 1, 0
    return names


def gram_matrix(feat: torch.Tensor) -> torch.Tensor:
    b, c, h, w = feat.shape
    f = feat.view(b, c, h * w)
    return f @ f.transpose(1, 2) / (c * h * w)


class VGGFeatures(nn.Module):
    """Frozen VGG-19 trunk that records the activations of chosen layers through hooks."""

    def __init__(self, device: torch.device | str = "cpu", pretrained: bool = True):
        super().__init__()
        weights = models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        features = models.vgg19(weights=weights).features
        for m in features:
            if isinstance(m, nn.ReLU):
                m.inplace = False          # hooks must see un-modified tensors
        for p in features.parameters():
            p.requires_grad_(False)
        self.features = features.to(device).eval()
        self.layer_index = _named_vgg_layers(self.features)
        self.device = torch.device(device)
        self._store: dict[str, torch.Tensor] = {}
        self._hooks = []

    def watch(self, layers: list[str]) -> int:
        """Register forward hooks on the given layers; returns the last index needed."""
        for h in self._hooks:
            h.remove()
        self._hooks, self._store = [], {}
        for name in layers:
            if name not in self.layer_index:
                raise ValueError(f"unknown layer {name}; choose from {list(self.layer_index)}")
            idx = self.layer_index[name]
            self._hooks.append(self.features[idx].register_forward_hook(self._make_hook(name)))
        return max(self.layer_index[n] for n in layers)

    def _make_hook(self, name):
        def hook(_module, _inp, out):
            self._store[name] = out
        return hook

    def forward(self, img01: torch.Tensor, last: int) -> dict[str, torch.Tensor]:
        """img01: (1, 3, H, W) in [0, 1]. Runs the trunk only up to the deepest watched layer."""
        x = (img01 - IMAGENET_MEAN.to(img01.device)) / IMAGENET_STD.to(img01.device)
        self._store = {}
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i >= last:
                break
        return dict(self._store)


def load_image(img: Image.Image, long_side: int, device) -> torch.Tensor:
    img = img.convert("RGB")
    w, h = img.size
    s = long_side / max(w, h)
    img = img.resize((max(8, round(w * s)), max(8, round(h * s))), Image.Resampling.LANCZOS)
    return TF.to_tensor(img).unsqueeze(0).to(device)


def to_pil(t: torch.Tensor) -> Image.Image:
    return TF.to_pil_image(t.detach().clamp(0, 1).squeeze(0).cpu())


class GatysStyleTransfer:
    def __init__(self, device: torch.device | str | None = None, pretrained: bool = True):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.vgg = VGGFeatures(device, pretrained)
        self.device = self.vgg.device

    @torch.no_grad()
    def _targets(self, content, style, cfg: StyleConfig, last: int):
        c_feats = self.vgg(content, last)
        s_feats = self.vgg(style, last)
        return (c_feats[cfg.content_layer].detach(),
                {n: gram_matrix(s_feats[n]).detach() for n in cfg.style_layer_weights})

    def run(self, content_img: Image.Image, style_img: Image.Image, cfg: StyleConfig,
            progress=None) -> dict:
        t0 = time.time()
        torch.manual_seed(cfg.seed)
        content = load_image(content_img, cfg.size, self.device)
        style = load_image(style_img, cfg.size, self.device)
        layers = list(dict.fromkeys([cfg.content_layer, *cfg.style_layer_weights]))
        last = self.vgg.watch(layers)
        c_target, s_targets = self._targets(content, style, cfg, last)

        if cfg.init == "noise":
            gen = torch.rand_like(content)
        else:
            gen = content.clone()
        gen.requires_grad_(True)
        opt = torch.optim.LBFGS([gen], lr=1.0, max_iter=20, history_size=50)
        state = {"it": 0, "c": 0.0, "s": 0.0, "history": []}

        def closure():
            opt.zero_grad()
            feats = self.vgg(gen, last)
            c_loss = F.mse_loss(feats[cfg.content_layer], c_target)
            s_loss = sum(w * F.mse_loss(gram_matrix(feats[n]), s_targets[n])
                         for n, w in cfg.style_layer_weights.items())
            loss = cfg.content_weight * c_loss + cfg.style_weight * s_loss
            if cfg.tv_weight:
                tv = (gen[..., 1:, :] - gen[..., :-1, :]).abs().mean() + \
                     (gen[..., :, 1:] - gen[..., :, :-1]).abs().mean()
                loss = loss + cfg.tv_weight * tv
            loss.backward()
            state["it"] += 1
            state["c"], state["s"] = c_loss.item(), s_loss.item()
            if state["it"] % 25 == 0 or state["it"] == 1:
                state["history"].append((state["it"], state["c"], state["s"]))
            if progress is not None:
                progress(min(state["it"], cfg.steps), cfg.steps)
            return loss

        while state["it"] < cfg.steps:
            opt.step(closure)
            with torch.no_grad():
                gen.clamp_(0, 1)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return {"image": to_pil(gen), "content_loss": state["c"], "style_loss": state["s"],
                "seconds": time.time() - t0, "iterations": state["it"], "history": state["history"],
                "config": cfg.to_dict()}

    @torch.no_grad()
    def losses(self, generated: Image.Image, content_img: Image.Image, style_img: Image.Image,
               cfg: StyleConfig) -> dict:
        """Unweighted content and style loss of any image against a content/style pair
        (used as independent evaluation metrics)."""
        content = load_image(content_img, cfg.size, self.device)
        style = load_image(style_img, cfg.size, self.device)
        gen = TF.to_tensor(generated.convert("RGB").resize(
            (content.shape[3], content.shape[2]), Image.Resampling.LANCZOS)).unsqueeze(0).to(self.device)
        layers = list(dict.fromkeys([cfg.content_layer, *cfg.style_layer_weights]))
        last = self.vgg.watch(layers)
        c_target, s_targets = self._targets(content, style, cfg, last)
        feats = self.vgg(gen, last)
        return {"content_loss": F.mse_loss(feats[cfg.content_layer], c_target).item(),
                "style_loss": float(sum(w * F.mse_loss(gram_matrix(feats[n]), s_targets[n])
                                        for n, w in cfg.style_layer_weights.items()))}
