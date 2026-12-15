"""Subject analyzer network (Part 1).

One definition shared by the training scripts in notebooks/ and by engine.py,
so the app runs exactly the architecture that was trained.

SubjectNet = ImageNet ResNet-18 backbone + a breed head, plus an optional
species head for the hierarchical extension.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224
# ResNet-18 blocks from input to output. "Unfreeze k blocks" = the last k.
BLOCKS = ["layer1", "layer2", "layer3", "layer4"]


def eval_transform(img_size: int = IMG_SIZE) -> T.Compose:
    """Deterministic preprocessing for validation, test and the app."""
    return T.Compose([
        T.Resize(int(img_size * 256 / 224)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class SubjectNet(nn.Module):
    def __init__(self, num_classes: int, num_species: int = 0,
                 pretrained: bool = True, dropout: float = 0.0):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        feat_dim = backbone.fc.in_features  # 512
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(feat_dim, num_classes)
        self.species_head = nn.Linear(feat_dim, num_species) if num_species else None
        self.unfreeze_blocks = len(BLOCKS)

    def forward(self, x: torch.Tensor) -> dict:
        f = self.dropout(self.backbone(x))
        out = {"breed": self.head(f)}
        if self.species_head is not None:
            out["species"] = self.species_head(f)
        return out

    def set_trainable(self, unfreeze_blocks: int) -> None:
        """Freeze the whole backbone, then unfreeze its last `unfreeze_blocks` blocks.

        0 = frozen-backbone baseline (only the heads train).
        """
        if not 0 <= unfreeze_blocks <= len(BLOCKS):
            raise ValueError(f"unfreeze_blocks must be in 0..{len(BLOCKS)}")
        self.unfreeze_blocks = unfreeze_blocks
        for p in self.backbone.parameters():
            p.requires_grad = False
        for name in BLOCKS[len(BLOCKS) - unfreeze_blocks:]:
            for p in getattr(self.backbone, name).parameters():
                p.requires_grad = True

    def train(self, mode: bool = True):
        """Frozen parts stay in eval mode.

        Without this, BatchNorm layers in a "frozen" block would still update
        their running mean/variance during training, so the backbone would not
        really be frozen.
        """
        super().train(mode)
        if mode:
            for module in self.backbone.children():
                params = list(module.parameters())
                if params and not any(p.requires_grad for p in params):
                    module.eval()
        return self

    def count_params(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


def joint_breed_probs(breed_logits: torch.Tensor, species_logits: torch.Tensor,
                      species_of_class: list[int]) -> torch.Tensor:
    """Hierarchical inference: p(breed) * p(species of that breed), renormalised.

    A breed whose species the species head rejects is pushed down, so the
    breed and species predictions are always consistent.
    """
    p_breed = breed_logits.softmax(dim=1)
    p_species = species_logits.softmax(dim=1)
    idx = torch.as_tensor(species_of_class, device=breed_logits.device)
    joint = p_breed * p_species[:, idx]
    return joint / joint.sum(dim=1, keepdim=True)


def load_analyzer(path: str | Path, device: torch.device | str = "cpu"):
    """Load a checkpoint written by notebooks/part1_common.save_checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = SubjectNet(
        num_classes=len(ckpt["classes"]),
        num_species=ckpt.get("num_species", 0),
        pretrained=False,  # the weights come from the checkpoint
        dropout=ckpt.get("dropout", 0.0),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
