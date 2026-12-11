"""CycleGAN adversarial, cycle-consistency, and identity objectives."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class AdversarialLoss(nn.Module):
    """GAN objective using least-squares or binary-cross-entropy logits."""

    def __init__(self, mode: str = "lsgan"):
        super().__init__()
        if mode not in {"lsgan", "vanilla"}:
            raise ValueError("GAN mode must be 'lsgan' or 'vanilla'.")
        self.mode = mode
        self.criterion: nn.Module = (
            nn.MSELoss() if mode == "lsgan" else nn.BCEWithLogitsLoss()
        )

    def forward(self, prediction: torch.Tensor, is_real: bool) -> torch.Tensor:
        target = torch.ones_like(prediction) if is_real else torch.zeros_like(prediction)
        return self.criterion(prediction, target)


def cycle_consistency_loss(
    reconstructed: torch.Tensor,
    original: torch.Tensor,
) -> torch.Tensor:
    """L1 distance between an input and its round-trip reconstruction."""
    return F.l1_loss(reconstructed, original)


def identity_loss(
    identity: torch.Tensor,
    original: torch.Tensor,
) -> torch.Tensor:
    """L1 distance used to discourage unnecessary changes within a domain."""
    return F.l1_loss(identity, original)
