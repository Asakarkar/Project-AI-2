"""CycleGAN optimization loop with AMP, schedules, logging, and recovery."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw
from torch import nn

from src.evaluation.cyclegan_preservation import CycleGANPreservationHooks
from src.training.checkpoint_manager import CheckpointManager, capture_random_state
from src.training.losses import (
    AdversarialLoss,
    cycle_consistency_loss,
    identity_loss,
)

logger = logging.getLogger(__name__)


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        resolved = device
    elif device == "auto":
        resolved = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if resolved.type not in {"cpu", "cuda"}:
        raise ValueError("CycleGAN training supports only CPU and CUDA devices.")
    return resolved


def _set_requires_grad(modules: list[nn.Module], enabled: bool) -> None:
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(enabled)


def _flatten_numeric_metrics(
    metrics: dict[str, Any],
    prefix: str = "",
) -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key, value in metrics.items():
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(_flatten_numeric_metrics(value, name))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flattened[name] = float(value)
    return flattened


class CycleGANTrainer:
    """Train a CycleGAN using batches containing normalized ``A`` and ``B``."""

    def __init__(
        self,
        model: nn.Module,
        *,
        device: str | torch.device = "auto",
        learning_rate: float = 2e-4,
        beta1: float = 0.5,
        lambda_adversarial: float = 1.0,
        lambda_cycle: float = 10.0,
        lambda_identity: float = 5.0,
        gan_mode: str = "lsgan",
        epochs: int = 2,
        scheduler: str = "linear",
        decay_start_epoch: int = 1,
        amp: bool = False,
        precision: str = "fp32",
        max_grad_norm: float | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        checkpoint_every_epochs: int = 1,
        log_dir: str | Path | None = None,
        sample_dir: str | Path | None = None,
        log_every_steps: int = 10,
        preservation_hooks: CycleGANPreservationHooks | None = None,
        checkpoint_metadata: dict[str, Any] | None = None,
    ):
        if learning_rate <= 0 or not math.isfinite(learning_rate):
            raise ValueError("learning_rate must be finite and positive.")
        if not 0 <= beta1 < 1:
            raise ValueError("beta1 must be in [0, 1).")
        for name, value in (
            ("lambda_adversarial", lambda_adversarial),
            ("lambda_cycle", lambda_cycle),
            ("lambda_identity", lambda_identity),
        ):
            if value < 0 or not math.isfinite(value):
                raise ValueError(f"{name} must be finite and non-negative.")
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        if scheduler not in {"linear", "constant"}:
            raise ValueError("scheduler must be 'linear' or 'constant'.")
        if not 1 <= decay_start_epoch <= epochs:
            raise ValueError("decay_start_epoch must be between 1 and epochs.")
        if precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("precision must be 'fp32', 'fp16', or 'bf16'.")
        if max_grad_norm is not None and (
            max_grad_norm <= 0 or not math.isfinite(max_grad_norm)
        ):
            raise ValueError("max_grad_norm must be finite and positive when set.")
        if checkpoint_every_epochs < 0:
            raise ValueError("checkpoint_every_epochs must be non-negative.")
        if log_every_steps <= 0:
            raise ValueError("log_every_steps must be positive.")

        self.model = model
        self.device = _resolve_device(device)
        self.model.to(self.device)
        self.epochs = epochs
        self.scheduler_name = scheduler
        self.decay_start_epoch = decay_start_epoch
        self.lambda_adversarial = lambda_adversarial
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity
        self.criterion_gan = AdversarialLoss(gan_mode)
        self.max_grad_norm = max_grad_norm
        self.checkpoint_manager = checkpoint_manager
        self.checkpoint_metadata = checkpoint_metadata or {}
        self.checkpoint_every_epochs = checkpoint_every_epochs
        self.log_every_steps = log_every_steps
        self.sample_dir = (
            Path(sample_dir)
            if sample_dir is not None
            else (
                checkpoint_manager.directory / "samples"
                if checkpoint_manager is not None
                else None
            )
        )
        self.preservation_hooks = preservation_hooks or CycleGANPreservationHooks()
        self.global_step = 0
        self.completed_epochs = 0
        self.autocast_enabled = bool(amp and self.device.type == "cuda")
        self.autocast_dtype = (
            torch.bfloat16 if precision == "bf16" else torch.float16
        )
        if amp and self.device.type != "cuda":
            logger.info("Automatic mixed precision is disabled on CPU.")
        if self.autocast_enabled and precision == "fp32":
            self.autocast_enabled = False
            logger.info("AMP requested with fp32 precision; using full precision.")
        if (
            self.autocast_enabled
            and precision == "bf16"
            and not torch.cuda.is_bf16_supported()
        ):
            self.autocast_enabled = False
            logger.warning("CUDA bf16 is unsupported; mixed precision is disabled.")

        self.optimizer_generator = torch.optim.Adam(
            list(model.G_A2B.parameters()) + list(model.G_B2A.parameters()),
            lr=learning_rate,
            betas=(beta1, 0.999),
        )
        self.optimizer_discriminator = torch.optim.Adam(
            list(model.D_A.parameters()) + list(model.D_B.parameters()),
            lr=learning_rate,
            betas=(beta1, 0.999),
        )
        self.schedulers = {
            "generator": self._make_scheduler(self.optimizer_generator),
            "discriminator": self._make_scheduler(self.optimizer_discriminator),
        }
        scaler_enabled = self.autocast_enabled and precision == "fp16"
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
        self.writer = None
        if log_dir is not None:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as error:
                raise RuntimeError(
                    "TensorBoard is required when log_dir is set. "
                    "Install the project's training dependencies."
                ) from error
            self.writer = SummaryWriter(log_dir=str(log_dir))

    def _make_scheduler(self, optimizer: torch.optim.Optimizer):
        if self.scheduler_name == "constant":
            return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

        def linear_decay(epoch_index: int) -> float:
            completed = epoch_index + 1
            decay_length = max(1, self.epochs - self.decay_start_epoch + 1)
            return max(
                0.0,
                1.0 - max(0, completed - self.decay_start_epoch) / decay_length,
            )

        return torch.optim.lr_scheduler.LambdaLR(optimizer, linear_decay)

    def _autocast(self):
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.autocast_dtype,
            enabled=self.autocast_enabled,
        )

    def _prepare_batch(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(batch, dict) or "A" not in batch or "B" not in batch:
            raise ValueError("Each CycleGAN batch must be a mapping with 'A' and 'B'.")
        domains = []
        for domain in ("A", "B"):
            tensor = batch[domain]
            if not isinstance(tensor, torch.Tensor):
                tensor = torch.as_tensor(tensor)
            if tensor.ndim != 4:
                raise ValueError(f"Domain {domain} batch must have four dimensions.")
            if tensor.shape[1] in (1, 3):
                pass
            elif tensor.shape[-1] in (1, 3):
                tensor = tensor.permute(0, 3, 1, 2)
            else:
                raise ValueError(
                    f"Domain {domain} batch must contain 1- or 3-channel images."
                )
            tensor = tensor.to(self.device, dtype=torch.float32, non_blocking=True)
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"Domain {domain} batch contains non-finite pixels.")
            domains.append(tensor)
        if domains[0].shape[0] != domains[1].shape[0]:
            raise ValueError("Day and night batch sizes must match.")
        if domains[0].shape[1:] != domains[1].shape[1:]:
            raise ValueError("Day and night image channel and spatial sizes must match.")
        return domains[0], domains[1]

    def _clip_gradients(self, parameters: list[nn.Parameter]) -> None:
        if self.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(parameters, self.max_grad_norm)

    def _train_batch(
        self,
        real_a: torch.Tensor,
        real_b: torch.Tensor,
    ) -> dict[str, float]:
        generators = [self.model.G_A2B, self.model.G_B2A]
        discriminators = [self.model.D_A, self.model.D_B]
        _set_requires_grad(discriminators, False)
        self.optimizer_generator.zero_grad(set_to_none=True)

        with self._autocast():
            fake_b = self.model.G_A2B(real_a)
            rec_a = self.model.G_B2A(fake_b)
            fake_a = self.model.G_B2A(real_b)
            rec_b = self.model.G_A2B(fake_a)
            identity_a = self.model.G_B2A(real_a)
            identity_b = self.model.G_A2B(real_b)

            adversarial_a2b = self.criterion_gan(self.model.D_B(fake_b), True)
            adversarial_b2a = self.criterion_gan(self.model.D_A(fake_a), True)
            cycle_a = cycle_consistency_loss(rec_a, real_a)
            cycle_b = cycle_consistency_loss(rec_b, real_b)
            identity_a_loss = identity_loss(identity_a, real_a)
            identity_b_loss = identity_loss(identity_b, real_b)
            generator_loss = (
                self.lambda_adversarial * (adversarial_a2b + adversarial_b2a)
                + self.lambda_cycle * (cycle_a + cycle_b)
                + self.lambda_identity * (identity_a_loss + identity_b_loss)
            )

        if not bool(torch.isfinite(generator_loss).all()):
            raise FloatingPointError("Non-finite generator loss encountered.")
        self.scaler.scale(generator_loss).backward()
        generator_parameters = [
            parameter for module in generators for parameter in module.parameters()
        ]
        self.scaler.unscale_(self.optimizer_generator)
        self._clip_gradients(generator_parameters)
        self.scaler.step(self.optimizer_generator)
        self.scaler.update()

        _set_requires_grad(discriminators, True)
        self.optimizer_discriminator.zero_grad(set_to_none=True)
        with self._autocast():
            loss_d_a_real = self.criterion_gan(self.model.D_A(real_a), True)
            loss_d_a_fake = self.criterion_gan(self.model.D_A(fake_a.detach()), False)
            loss_d_b_real = self.criterion_gan(self.model.D_B(real_b), True)
            loss_d_b_fake = self.criterion_gan(self.model.D_B(fake_b.detach()), False)
            discriminator_a = 0.5 * (loss_d_a_real + loss_d_a_fake)
            discriminator_b = 0.5 * (loss_d_b_real + loss_d_b_fake)
            discriminator_loss = 0.5 * (discriminator_a + discriminator_b)

        if not bool(torch.isfinite(discriminator_loss).all()):
            raise FloatingPointError("Non-finite discriminator loss encountered.")
        self.scaler.scale(discriminator_loss).backward()
        discriminator_parameters = [
            parameter for module in discriminators for parameter in module.parameters()
        ]
        self.scaler.unscale_(self.optimizer_discriminator)
        self._clip_gradients(discriminator_parameters)
        self.scaler.step(self.optimizer_discriminator)
        self.scaler.update()

        losses = {
            "generator": generator_loss,
            "generator_adversarial": adversarial_a2b + adversarial_b2a,
            "cycle": cycle_a + cycle_b,
            "identity": identity_a_loss + identity_b_loss,
            "discriminator": discriminator_loss,
            "discriminator_a": discriminator_a,
            "discriminator_b": discriminator_b,
        }
        numeric_losses: dict[str, float] = {}
        for name, value in losses.items():
            scalar = float(value.detach().float().cpu().item())
            if not math.isfinite(scalar):
                raise FloatingPointError(f"Non-finite {name} loss encountered.")
            numeric_losses[name] = scalar
        return numeric_losses

    def _evaluate(
        self,
        validation_loader: Any | None,
    ) -> dict[str, Any]:
        if validation_loader is None:
            return {
                "status": "not_evaluated",
                "reason": "No validation loader with both domains was provided.",
            }
        self.model.eval()
        totals: dict[str, float] = {}
        seen = 0
        with torch.no_grad():
            for batch in validation_loader:
                real_a, real_b = self._prepare_batch(batch)
                with self._autocast():
                    metrics = self.preservation_hooks.evaluate(
                        self.model, real_a, real_b
                    )
                numeric = _flatten_numeric_metrics(metrics)
                for name, value in numeric.items():
                    totals[name] = totals.get(name, 0.0) + value * real_a.shape[0]
                seen += real_a.shape[0]
        if not seen:
            raise RuntimeError("Validation DataLoader produced no image batches.")
        averaged: dict[str, Any] = {}
        for section in (
            "geometry_preservation",
            "perceptual_similarity",
            "identity_consistency",
        ):
            section_metrics = {
                key[len(section) + 1 :]: value / seen
                for key, value in totals.items()
                if key.startswith(f"{section}/")
            }
            is_configured = section in {"geometry_preservation", "perceptual_similarity"}
            averaged[section] = {
                "status": "measured" if section_metrics else (
                    "not_configured" if is_configured else "measured"
                ),
                "metrics": section_metrics or None,
            }
        return {"status": "measured", **averaged}

    def _save_sample(
        self,
        real_a: torch.Tensor,
        real_b: torch.Tensor,
        epoch: int,
    ) -> Path | None:
        if self.sample_dir is None:
            return None
        self.sample_dir.mkdir(parents=True, exist_ok=True)
        self.model.eval()
        with torch.no_grad():
            fake_b = self.model.G_A2B(real_a)
            rec_a = self.model.G_B2A(fake_b)
            fake_a = self.model.G_B2A(real_b)
            rec_b = self.model.G_A2B(fake_a)
        image_rows = [
            ("Day input", real_a),
            ("Day to night", fake_b),
            ("Day cycle reconstruction", rec_a),
            ("Night input", real_b),
            ("Night to day", fake_a),
            ("Night cycle reconstruction", rec_b),
        ]
        count = min(4, real_a.shape[0])
        tile_height, tile_width = real_a.shape[-2:]
        label_width, label_height, gap = 160, 20, 4
        canvas = Image.new(
            "RGB",
            (
                label_width + count * tile_width + (count - 1) * gap,
                len(image_rows) * (tile_height + label_height + gap),
            ),
            "white",
        )
        draw = ImageDraw.Draw(canvas)
        for row_index, (label, batch) in enumerate(image_rows):
            y = row_index * (tile_height + label_height + gap)
            draw.text((2, y + 2), label, fill="black")
            for column in range(count):
                pixels = batch[column].detach().float().cpu()
                pixels = ((pixels.clamp(-1, 1) + 1.0) * 127.5).round()
                array = pixels.permute(1, 2, 0).byte().numpy()
                if array.shape[-1] == 1:
                    tile = Image.fromarray(array[..., 0]).convert("RGB")
                else:
                    tile = Image.fromarray(array[..., :3])
                x = label_width + column * (tile_width + gap)
                canvas.paste(tile, (x, y + label_height))
        destination = self.sample_dir / f"epoch_{epoch:04d}.png"
        canvas.save(destination)
        return destination

    def _checkpoint_state(self, epoch: int, epoch_complete: bool) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "config": self.checkpoint_metadata,
            "optimizers": {
                "generator": self.optimizer_generator.state_dict(),
                "discriminator": self.optimizer_discriminator.state_dict(),
            },
            "schedulers": {
                name: scheduler.state_dict()
                for name, scheduler in self.schedulers.items()
            },
            "scaler": self.scaler.state_dict(),
            "epoch": epoch,
            "epoch_complete": epoch_complete,
            "global_step": self.global_step,
            "rng_state": capture_random_state(),
        }

    def _save_checkpoint(self, epoch: int, epoch_complete: bool) -> None:
        if self.checkpoint_manager is None:
            return
        state = self._checkpoint_state(epoch, epoch_complete)
        self.checkpoint_manager.save(state)
        if (
            epoch_complete
            and self.checkpoint_every_epochs
            and epoch % self.checkpoint_every_epochs == 0
        ):
            self.checkpoint_manager.save(
                state,
                filename=f"epoch_{epoch:04d}.pt",
            )

    def _restore_checkpoint(self) -> int:
        if self.checkpoint_manager is None:
            raise ValueError("Cannot resume without a CheckpointManager.")
        state = self.checkpoint_manager.load_latest_if_available(
            map_location=self.device
        )
        if state is None:
            logger.info("No latest checkpoint found; starting a fresh run.")
            return 0
        required = ("model", "optimizers", "epoch")
        if any(key not in state for key in required):
            raise ValueError("Checkpoint is missing required model/training state.")
        self.model.load_state_dict(state["model"])
        self.optimizer_generator.load_state_dict(
            state["optimizers"]["generator"]
        )
        self.optimizer_discriminator.load_state_dict(
            state["optimizers"]["discriminator"]
        )
        for name, scheduler in self.schedulers.items():
            scheduler.load_state_dict(state["schedulers"][name])
        if "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])
        epoch = int(state["epoch"])
        complete = bool(state.get("epoch_complete", True))
        self.completed_epochs = epoch if complete else max(0, epoch - 1)
        self.global_step = int(state.get("global_step", 0))
        logger.info(
            "Restored CycleGAN checkpoint at epoch %d (complete=%s, step=%d).",
            epoch,
            complete,
            self.global_step,
        )
        return self.completed_epochs

    def fit(
        self,
        train_loader: Any,
        *,
        validation_loader: Any | None = None,
        resume: bool = False,
    ) -> list[dict[str, Any]]:
        start_epoch = self._restore_checkpoint() if resume else 0
        history: list[dict[str, Any]] = []
        current_epoch: int | None = None
        try:
            for epoch_index in range(start_epoch, self.epochs):
                current_epoch = epoch_index + 1
                dataset = getattr(train_loader, "dataset", None)
                set_epoch = getattr(dataset, "set_epoch", None)
                if callable(set_epoch):
                    set_epoch(epoch_index)
                self.model.train()
                totals: dict[str, float] = {}
                sample_a: torch.Tensor | None = None
                sample_b: torch.Tensor | None = None
                batch_count = 0

                for batch in train_loader:
                    real_a, real_b = self._prepare_batch(batch)
                    batch_metrics = self._train_batch(real_a, real_b)
                    sample_a, sample_b = real_a.detach(), real_b.detach()
                    self.global_step += 1
                    batch_count += 1
                    for name, value in batch_metrics.items():
                        totals[name] = totals.get(name, 0.0) + value
                    if self.writer is not None and self.global_step % self.log_every_steps == 0:
                        for name, value in batch_metrics.items():
                            self.writer.add_scalar(
                                f"train/{name}", value, self.global_step
                            )

                if batch_count == 0 or sample_a is None or sample_b is None:
                    raise RuntimeError("Training DataLoader produced no image batches.")

                for scheduler in self.schedulers.values():
                    scheduler.step()
                epoch_metrics: dict[str, Any] = {
                    name: value / batch_count for name, value in totals.items()
                }
                epoch_metrics["epoch"] = current_epoch
                epoch_metrics["learning_rate_generator"] = (
                    self.optimizer_generator.param_groups[0]["lr"]
                )
                epoch_metrics["learning_rate_discriminator"] = (
                    self.optimizer_discriminator.param_groups[0]["lr"]
                )

                evaluation = self._evaluate(validation_loader)
                epoch_metrics["evaluation"] = evaluation
                sample_path = self._save_sample(sample_a, sample_b, current_epoch)
                if sample_path is not None:
                    epoch_metrics["sample_path"] = str(sample_path)

                if self.writer is not None:
                    for name, value in _flatten_numeric_metrics(epoch_metrics).items():
                        self.writer.add_scalar(
                            f"epoch/{name}", value, current_epoch
                        )

                self.completed_epochs = current_epoch
                self._save_checkpoint(current_epoch, epoch_complete=True)
                history.append(epoch_metrics)
                logger.info(
                    "CycleGAN epoch %d/%d: G=%.5f D=%.5f cycle=%.5f identity=%.5f",
                    current_epoch,
                    self.epochs,
                    epoch_metrics["generator"],
                    epoch_metrics["discriminator"],
                    epoch_metrics["cycle"],
                    epoch_metrics["identity"],
                )
                if self.sample_dir is not None:
                    evaluation_path = self.sample_dir / f"evaluation_{current_epoch:04d}.json"
                    evaluation_path.write_text(
                        json.dumps(evaluation, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
        except KeyboardInterrupt:
            if current_epoch is not None:
                self._save_checkpoint(current_epoch, epoch_complete=False)
            logger.warning(
                "Training interrupted; resumable state saved at epoch %s.",
                current_epoch,
            )
            raise
        finally:
            if self.writer is not None:
                self.writer.close()
                self.writer = None
        return history
