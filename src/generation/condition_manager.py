"""Extensible, explicitly recorded post-generation condition simulations."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

ConditionHandler = Callable[[Image.Image, float, int], Image.Image]


def _low_illumination(image: Image.Image, intensity: float, seed: int) -> Image.Image:
    del seed
    return ImageEnhance.Brightness(image).enhance(1.0 - 0.85 * intensity)


def _infrared_grayscale(image: Image.Image, intensity: float, seed: int) -> Image.Image:
    del seed
    grayscale = ImageOps.grayscale(image).convert("RGB")
    return Image.blend(image, grayscale, intensity)


def _moonlight(image: Image.Image, intensity: float, seed: int) -> Image.Image:
    del seed
    cool = Image.new("RGB", image.size, (126, 158, 220))
    tinted = Image.blend(image, cool, 0.35 * intensity)
    return ImageEnhance.Brightness(tinted).enhance(1.0 + 0.18 * intensity)


def _fog(image: Image.Image, intensity: float, seed: int) -> Image.Image:
    del seed
    fog_color = Image.new("RGB", image.size, (210, 218, 222))
    hazy = Image.blend(image, fog_color, 0.65 * intensity)
    radius = max(0.0, 3.0 * intensity)
    return hazy.filter(ImageFilter.GaussianBlur(radius=radius)) if radius else hazy


def _rain(image: Image.Image, intensity: float, seed: int) -> Image.Image:
    if intensity == 0:
        return image.copy()
    rng = random.Random(seed)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = image.size
    streak_count = max(1, round(width * height * 0.0015 * intensity))
    alpha = round(35 + 100 * intensity)
    for _ in range(streak_count):
        x = rng.randrange(width)
        y = rng.randrange(height)
        length = rng.randint(4, max(5, round(12 + 30 * intensity)))
        draw.line(
            (x, y, x - max(1, length // 5), min(height - 1, y + length)),
            fill=(205, 220, 235, alpha),
            width=1,
        )
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def _gamma_adjustment(image: Image.Image, intensity: float, seed: int) -> Image.Image:
    del seed
    if intensity == 0.0:
        return image.copy()
    gamma = 1.0 + 1.8 * intensity
    arr = np.asarray(image, dtype=np.float32) / 255.0
    adjusted = np.power(np.clip(arr, 0.0, 1.0), gamma)
    return Image.fromarray(np.clip(np.round(adjusted * 255.0), 0, 255).astype(np.uint8))


def _sensor_noise(image: Image.Image, intensity: float, seed: int) -> Image.Image:
    if intensity == 0.0:
        return image.copy()
    rng = np.random.default_rng(seed)
    arr = np.asarray(image, dtype=np.float32)
    read_sigma = 25.0 * intensity
    shot_sigma = 0.35 * intensity * np.sqrt(np.clip(arr, 0.0, 255.0))
    noise = rng.normal(0.0, 1.0, size=arr.shape) * (read_sigma + shot_sigma)
    noisy = np.clip(np.round(arr + noise), 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def _spatial_illumination(image: Image.Image, intensity: float, seed: int) -> Image.Image:
    if intensity == 0.0:
        return image.copy()
    rng = np.random.default_rng(seed)
    width, height = image.size
    cx = float(rng.uniform(0.35, 0.65)) * max(1, width)
    cy = float(rng.uniform(0.35, 0.65)) * max(1, height)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dist = np.sqrt(((xx - cx) / max(1.0, float(width))) ** 2 + ((yy - cy) / max(1.0, float(height))) ** 2) / math.sqrt(0.5)
    gain = np.clip(1.0 - 0.65 * intensity * (np.clip(dist, 0.0, 1.0) ** 1.6), 0.15, 1.0)
    arr = np.asarray(image, dtype=np.float32) * gain[..., None]
    return Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8))


def _vignette(image: Image.Image, intensity: float, seed: int) -> Image.Image:
    del seed
    if intensity == 0.0:
        return image.copy()
    width, height = image.size
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    half_w = max(1.0, width / 2.0)
    half_h = max(1.0, height / 2.0)
    dist = np.sqrt(((xx - half_w) / half_w) ** 2 + ((yy - half_h) / half_h) ** 2) / math.sqrt(2.0)
    mask = np.clip(1.0 - 0.55 * intensity * (np.clip(dist, 0.0, 1.0) ** 2.0), 0.25, 1.0)
    arr = np.asarray(image, dtype=np.float32) * mask[..., None]
    return Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8))


class ConditionManager:
    """Apply deterministic pixel effects, standalone or after learned translation.

    These effects are not CycleGAN conditioning controls. New handlers can be
    registered by name.
    """

    DEFAULT_HANDLERS: dict[str, ConditionHandler] = {
        "low_illumination": _low_illumination,
        "gamma_adjustment": _gamma_adjustment,
        "sensor_noise": _sensor_noise,
        "spatial_illumination": _spatial_illumination,
        "vignette": _vignette,
        "infrared_grayscale": _infrared_grayscale,
        "moonlight": _moonlight,
        "fog": _fog,
        "rain": _rain,
    }

    def __init__(
        self,
        handlers: Mapping[str, ConditionHandler] | None = None,
        intensity_limits: Mapping[str, float] | None = None,
    ):
        self.handlers = dict(self.DEFAULT_HANDLERS)
        self.intensity_limits: dict[str, float] = {}
        if intensity_limits:
            for name, limit in intensity_limits.items():
                normalized = str(name).strip().lower()
                if (
                    not isinstance(limit, (int, float))
                    or isinstance(limit, bool)
                    or not math.isfinite(float(limit))
                    or not 0.0 <= float(limit) <= 1.0
                ):
                    raise ValueError(f"Intensity limit for {name} must be in [0, 1].")
                self.intensity_limits[normalized] = float(limit)
        if handlers:
            for name, handler in handlers.items():
                self.register(name, handler)

    def register(self, name: str, handler: ConditionHandler) -> None:
        normalized = name.strip().lower()
        if not normalized or normalized == "day_to_night":
            raise ValueError("Condition name must be non-empty and not day_to_night.")
        if not callable(handler):
            raise TypeError("Condition handler must be callable.")
        self.handlers[normalized] = handler

    def apply(
        self,
        image: Image.Image,
        conditions: list[str] | tuple[str, ...] | None = None,
        *,
        settings: Mapping[str, float] | None = None,
        seed: int = 0,
    ) -> tuple[Image.Image, list[dict[str, Any]]]:
        configured = settings or {}
        output = image.convert("RGB")
        applied: list[dict[str, Any]] = []
        seen: set[str] = set()
        for condition in conditions or ():
            name = str(condition).strip().lower()
            if name in seen:
                raise ValueError(f"Condition listed more than once: {name}")
            seen.add(name)
            if name not in self.handlers:
                raise ValueError(f"Unsupported simulated condition: {name}")
            intensity = configured.get(name, 0.5)
            max_intensity = self.intensity_limits.get(name, 1.0)
            if (
                not isinstance(intensity, (int, float))
                or isinstance(intensity, bool)
                or not math.isfinite(float(intensity))
                or not 0.0 <= float(intensity) <= max_intensity
            ):
                raise ValueError(
                    f"Intensity for {name} must be between 0 and {max_intensity}."
                )
            output = self.handlers[name](output, float(intensity), seed)
            if not isinstance(output, Image.Image):
                raise TypeError(f"Condition handler {name} did not return a PIL image.")
            output = output.convert("RGB")
            applied.append(
                {
                    "name": name,
                    "intensity": float(intensity),
                    "implementation": "simulated_post_generation",
                    "learned_conditioning": False,
                    "seed": seed,
                }
            )
        return output, applied
