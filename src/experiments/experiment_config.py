"""Typed, validated configuration for real-versus-synthetic experiments."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentTrialConfig:
    name: str
    synthetic_ratio: float


@dataclass(frozen=True)
class ExperimentConfig:
    data_yaml: Path
    output_dir: Path
    trials: tuple[ExperimentTrialConfig, ...]
    model: str
    image_size: int
    batch_size: int
    epochs: int
    workers: int
    patience: int
    save_period: int
    close_mosaic: int
    amp: bool
    device: str
    seed: int
    deterministic: bool
    resume: bool
    pretrained: bool = False
    pretrained_weights: Path | None = None
    model_output_dir: Path | None = None
    budget_policy: str = "same_optimizer_steps"
    night_domain: str = "night"
    evaluation_confidence: float = 0.001
    prediction_confidence: float = 0.25
    match_iou: float = 0.5
    bootstrap_iterations: int = 1000
    confidence_level: float = 0.95
    evaluation_iou: float = 0.6
    evaluation_max_det: int = 300

    def validate(self) -> None:
        if not self.data_yaml:
            raise ValueError("An input YOLO data.yaml path is required.")
        if not self.output_dir:
            raise ValueError("An experiment output directory is required.")
        if not self.trials:
            raise ValueError("At least one synthetic ratio must be configured.")
        names: set[str] = set()
        ratios: set[float] = set()
        for trial in self.trials:
            if (
                not trial.name
                or not re.fullmatch(r"[A-Za-z0-9_.-]+", trial.name)
                or trial.name in {".", ".."}
            ):
                raise ValueError(
                    f"Experiment name must be a plain, safe identifier: {trial.name!r}."
                )
            if trial.name in names:
                raise ValueError(f"Experiment name is duplicated: {trial.name!r}.")
            names.add(trial.name)
            if (
                not isinstance(trial.synthetic_ratio, (int, float))
                or isinstance(trial.synthetic_ratio, bool)
                or not math.isfinite(trial.synthetic_ratio)
                or trial.synthetic_ratio < 0
            ):
                raise ValueError(
                    f"Synthetic ratio for {trial.name!r} must be finite and non-negative."
                )
            if float(trial.synthetic_ratio) in ratios:
                raise ValueError("Synthetic ratios must be unique.")
            ratios.add(float(trial.synthetic_ratio))
        if 0.0 not in ratios:
            raise ValueError("A real-only experiment with synthetic_ratio=0 is required.")
        if self.budget_policy not in {"same_epochs", "same_optimizer_steps"}:
            raise ValueError(
                "budget_policy must be 'same_epochs' or 'same_optimizer_steps'."
            )
        for name, value in (
            ("image_size", self.image_size),
            ("batch_size", self.batch_size),
            ("epochs", self.epochs),
            ("evaluation_max_det", self.evaluation_max_det),
            ("bootstrap_iterations", self.bootstrap_iterations),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.workers < 0 or self.patience < 0 or self.seed < 0:
            raise ValueError("workers, patience, and seed must be non-negative.")
        if self.save_period < -1 or self.close_mosaic < 0:
            raise ValueError("save_period must be >= -1 and close_mosaic non-negative.")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty architecture or checkpoint path.")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty device selector.")
        for name, value in (
            ("evaluation_confidence", self.evaluation_confidence),
            ("prediction_confidence", self.prediction_confidence),
            ("match_iou", self.match_iou),
            ("evaluation_iou", self.evaluation_iou),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} must be finite and in [0, 1].")
        if (
            not isinstance(self.confidence_level, (int, float))
            or isinstance(self.confidence_level, bool)
            or not math.isfinite(self.confidence_level)
            or not 0 < self.confidence_level < 1
        ):
            raise ValueError("confidence_level must be finite and between 0 and 1.")
        if not isinstance(self.night_domain, str) or not self.night_domain.strip():
            raise ValueError("night_domain must be a non-empty domain label.")
        normalized_night_domain = (
            self.night_domain.strip().lower().replace("_", "-").replace(" ", "-")
        )
        if normalized_night_domain not in {
            "night",
            "nighttime",
            "night-time",
            "nocturnal",
        }:
            raise ValueError("night_domain must identify a night-time domain.")
        for name, value in (
            ("amp", self.amp),
            ("deterministic", self.deterministic),
            ("resume", self.resume),
            ("pretrained", self.pretrained),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be true or false.")
        if self.pretrained_weights is not None and not self.pretrained:
            raise ValueError(
                "pretrained_weights requires pretrained=true and must be an explicit local file."
            )

    def to_dict(self) -> dict[str, object]:
        values = asdict(self)
        values["data_yaml"] = str(self.data_yaml)
        values["output_dir"] = str(self.output_dir)
        values["model_output_dir"] = (
            str(self.model_output_dir) if self.model_output_dir else None
        )
        values["pretrained_weights"] = (
            str(self.pretrained_weights) if self.pretrained_weights else None
        )
        return values


def target_synthetic_count(real_training_count: int, ratio: float) -> int:
    """Round requested ratios to image counts, retaining a sample for non-zero ratios."""
    if (
        real_training_count < 1
        or isinstance(ratio, bool)
        or not isinstance(ratio, (int, float))
        or ratio < 0
        or not math.isfinite(ratio)
    ):
        raise ValueError("Training count must be positive and ratio finite/non-negative.")
    if ratio == 0:
        return 0
    return max(1, math.floor(real_training_count * ratio + 0.5))


def epochs_for_budget(
    real_training_count: int,
    synthetic_training_count: int,
    *,
    batch_size: int,
    baseline_epochs: int,
    policy: str,
) -> tuple[int, int]:
    """Return a trial's epoch count and expected optimizer updates."""
    if real_training_count < 1 or synthetic_training_count < 0:
        raise ValueError("Training image counts are invalid.")
    if batch_size < 1 or baseline_epochs < 1:
        raise ValueError("batch_size and baseline_epochs must be positive.")
    if policy == "same_epochs":
        epochs = baseline_epochs
    elif policy == "same_optimizer_steps":
        baseline_steps = math.ceil(real_training_count / batch_size)
        trial_steps = math.ceil(
            (real_training_count + synthetic_training_count) / batch_size
        )
        epochs = max(
            1,
            round(baseline_epochs * baseline_steps / trial_steps),
        )
    else:
        raise ValueError(f"Unsupported training budget policy: {policy!r}.")
    steps = math.ceil(
        (real_training_count + synthetic_training_count) / batch_size
    )
    return epochs, epochs * steps
