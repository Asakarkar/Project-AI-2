"""Pluggable validation hooks for CycleGAN structure and appearance checks."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

MetricHook = Callable[[torch.Tensor, torch.Tensor], float | torch.Tensor]


def _metric_value(hook: MetricHook, source: torch.Tensor, translated: torch.Tensor) -> float:
    value = hook(source, translated)
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("Evaluation metric hooks must return a scalar.")
        value = float(value.detach().float().cpu().item())
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Evaluation metric hooks must return finite values.")
    return value


class CycleGANPreservationHooks:
    """Evaluate identity consistency and optional domain-specific metrics.

    Geometry and perceptual measurements require an explicitly supplied,
    validated evaluator (for example, an animal detector or feature encoder).
    When absent, their values remain ``None`` rather than implying preservation.
    Hooks receive NCHW tensors in the model's normalized range.
    """

    def __init__(
        self,
        *,
        geometry_metric: MetricHook | None = None,
        perceptual_metric: MetricHook | None = None,
    ):
        self.geometry_metric = geometry_metric
        self.perceptual_metric = perceptual_metric

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        real_a: torch.Tensor,
        real_b: torch.Tensor,
    ) -> dict[str, Any]:
        fake_b = model.G_A2B(real_a)
        fake_a = model.G_B2A(real_b)
        identity_a = model.G_B2A(real_a)
        identity_b = model.G_A2B(real_b)

        result: dict[str, Any] = {
            "geometry_preservation": {"status": "not_configured", "metrics": None},
            "perceptual_similarity": {"status": "not_configured", "metrics": None},
            "identity_consistency": {
                "status": "measured",
                "day_l1": float(torch.mean(torch.abs(identity_a - real_a)).cpu()),
                "night_l1": float(torch.mean(torch.abs(identity_b - real_b)).cpu()),
            },
        }
        result["identity_consistency"]["mean_l1"] = (
            result["identity_consistency"]["day_l1"]
            + result["identity_consistency"]["night_l1"]
        ) / 2.0

        if self.geometry_metric is not None:
            result["geometry_preservation"] = {
                "status": "measured",
                "metrics": {
                    "day_to_night": _metric_value(
                        self.geometry_metric, real_a, fake_b
                    ),
                    "night_to_day": _metric_value(
                        self.geometry_metric, real_b, fake_a
                    ),
                },
            }
        if self.perceptual_metric is not None:
            result["perceptual_similarity"] = {
                "status": "measured",
                "metrics": {
                    "day_to_night": _metric_value(
                        self.perceptual_metric, real_a, fake_b
                    ),
                    "night_to_day": _metric_value(
                        self.perceptual_metric, real_b, fake_a
                    ),
                },
            }
        return result
