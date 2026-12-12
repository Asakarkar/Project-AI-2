"""Load trained CycleGAN generators and translate individual images."""

from __future__ import annotations

import hashlib
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.data.preprocessor import ImagePreprocessor
from src.models.generator import ResNetGenerator

logger = logging.getLogger(__name__)


def resolve_inference_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        resolved = device
    elif device == "auto":
        resolved = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved = torch.device(device)
    if resolved.type not in {"cpu", "cuda"}:
        raise ValueError("Inference supports CPU and CUDA devices.")
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return resolved


def _generator_state(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a mapping of model state.")
    state: Any = checkpoint
    for key in ("model", "state_dict", "generator", "G_A2B"):
        candidate = state.get(key) if isinstance(state, dict) else None
        if isinstance(candidate, dict):
            state = candidate
            if key == "G_A2B":
                break

    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a generator state dictionary.")
    result: dict[str, torch.Tensor] = {}
    for raw_key, value in state.items():
        if not isinstance(raw_key, str) or not isinstance(value, torch.Tensor):
            continue
        key = raw_key
        for prefix in ("module.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        if key.startswith("G_A2B."):
            key = key[len("G_A2B.") :]
        if key.startswith("generator."):
            key = key[len("generator.") :]
        result[key] = value
    if not result:
        raise ValueError("Checkpoint contains no recognized G_A2B generator weights.")
    return result


class ImageGenerator:
    """Run deterministic, inference-only daytime-to-nighttime translation."""

    def __init__(
        self,
        generator: nn.Module,
        checkpoint_path: str | Path,
        *,
        resolution: int = 256,
        resize_mode: str = "letterbox",
        device: str | torch.device = "auto",
        amp: bool = False,
        precision: str = "fp16",
    ):
        if precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("precision must be 'fp32', 'fp16', or 'bf16'.")
        self.device = resolve_inference_device(device)
        self.generator = generator.to(self.device).eval()
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {self.checkpoint_path}")
        self.checkpoint_sha256 = self._file_sha256(self.checkpoint_path)
        self.resolution = resolution
        self.resize_mode = resize_mode
        self.preprocessor = ImagePreprocessor(
            resolution=resolution,
            resize_mode=resize_mode,
            normalization="minus_one_one",
        )
        self.amp_enabled = bool(
            amp and precision != "fp32" and self.device.type == "cuda"
        )
        self.amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        if (
            self.amp_enabled
            and precision == "bf16"
            and not torch.cuda.is_bf16_supported()
        ):
            logger.warning("CUDA bf16 unsupported; disabling inference AMP.")
            self.amp_enabled = False

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        model_config: dict[str, Any] | None = None,
        resolution: int = 256,
        resize_mode: str = "letterbox",
        device: str | torch.device = "auto",
        amp: bool = False,
        precision: str = "fp16",
    ) -> "ImageGenerator":
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {path}")
        target_device = resolve_inference_device(device)
        try:
            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
            raise ValueError(f"Cannot load CycleGAN checkpoint {path}: {error}") from error

        model_settings = dict(model_config or {})
        embedded_config = (
            checkpoint.get("config", {}).get("model", {})
            if isinstance(checkpoint, dict)
            and isinstance(checkpoint.get("config"), dict)
            else {}
        )
        model_settings = {**model_settings, **embedded_config}
        generator = ResNetGenerator(
            input_channels=int(model_settings.get("input_channels", 3)),
            output_channels=int(model_settings.get("output_channels", 3)),
            base_filters=int(model_settings.get("generator_filters", 64)),
            residual_blocks=int(model_settings.get("residual_blocks", 9)),
            dropout=float(model_settings.get("generator_dropout", 0.0)),
        )
        state = _generator_state(checkpoint)
        try:
            generator.load_state_dict(state, strict=True)
        except RuntimeError as error:
            raise ValueError(
                "Checkpoint G_A2B weights do not match the configured generator "
                f"architecture: {error}"
            ) from error
        return cls(
            generator,
            path,
            resolution=resolution,
            resize_mode=resize_mode,
            device=target_device,
            amp=amp,
            precision=precision,
        )

    @torch.inference_mode()
    def translate(self, image: Image.Image) -> Image.Image:
        pixels = self.preprocessor.process_image(image)
        tensor = (
            torch.from_numpy(pixels)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device, dtype=torch.float32)
        )
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        ):
            translated = self.generator(tensor)
        if translated.ndim != 4 or translated.shape[0] != 1:
            raise RuntimeError("Generator returned an invalid output tensor shape.")
        if not bool(torch.isfinite(translated).all()):
            raise FloatingPointError("Generator output contains non-finite pixel values.")
        if translated.shape[1] == 1:
            translated = translated.repeat(1, 3, 1, 1)
        if translated.shape[1] != 3:
            raise RuntimeError(
                f"Expected a three-channel generator output, got {translated.shape[1]}."
            )
        pixels_out = (
            translated[0]
            .float()
            .clamp(-1.0, 1.0)
            .add(1.0)
            .mul(127.5)
            .round()
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        if pixels_out.shape != (self.resolution, self.resolution, 3):
            raise RuntimeError(
                "Generator output dimensions do not match configured resolution."
            )
        return Image.fromarray(np.ascontiguousarray(pixels_out))
