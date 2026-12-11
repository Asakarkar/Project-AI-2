"""Configurable, conservative image quality and corruption checks."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageStat, UnidentifiedImageError


@dataclass(frozen=True)
class ImageQualityConfig:
    min_width: int = 16
    min_height: int = 16
    min_file_size: int = 1
    min_brightness: float | None = None
    max_brightness: float | None = None
    min_contrast: float | None = None
    min_edge_detail: float | None = None

    def __post_init__(self) -> None:
        for name in ("min_width", "min_height", "min_file_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name in (
            "min_brightness",
            "max_brightness",
            "min_contrast",
            "min_edge_detail",
        ):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite non-negative number.")
        if (
            self.min_brightness is not None
            and self.max_brightness is not None
            and self.min_brightness > self.max_brightness
        ):
            raise ValueError("min_brightness must not exceed max_brightness.")


def inspect_image_quality(
    image_path: str | Path,
    config: ImageQualityConfig | None = None,
) -> dict[str, Any]:
    """Measure basic image properties without changing the source file.

    Only decoding, minimum dimensions, and minimum size are hard errors by
    default. Brightness/detail thresholds are opt-in so valid night imagery is
    not rejected by arbitrary thresholds.
    """
    path = Path(image_path)
    rules = config or ImageQualityConfig()
    errors: list[str] = []
    warnings: list[str] = []
    result: dict[str, Any] = {
        "image_path": str(path),
        "width": None,
        "height": None,
        "file_size": None,
        "brightness_mean": None,
        "contrast_stddev": None,
        "edge_detail_mean": None,
        "status": "invalid",
        "errors": errors,
        "warnings": warnings,
    }

    try:
        result["file_size"] = path.stat().st_size
        if result["file_size"] < rules.min_file_size:
            errors.append(f"File size is below minimum ({rules.min_file_size} bytes).")
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            grayscale = image.convert("L")
            result["width"], result["height"] = image.size
            result["brightness_mean"] = ImageStat.Stat(grayscale).mean[0]
            result["contrast_stddev"] = ImageStat.Stat(grayscale).stddev[0]
            result["edge_detail_mean"] = ImageStat.Stat(
                grayscale.filter(ImageFilter.FIND_EDGES)
            ).mean[0]
    except (
        OSError,
        ValueError,
        SyntaxError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
    ) as error:
        errors.append(f"Image cannot be decoded: {error}")
        return result

    if result["width"] < rules.min_width:
        errors.append(f"Image width is below minimum ({rules.min_width}).")
    if result["height"] < rules.min_height:
        errors.append(f"Image height is below minimum ({rules.min_height}).")
    brightness = result["brightness_mean"]
    contrast = result["contrast_stddev"]
    edge_detail = result["edge_detail_mean"]
    if rules.min_brightness is not None and brightness < rules.min_brightness:
        warnings.append("Brightness is below the configured threshold.")
    if rules.max_brightness is not None and brightness > rules.max_brightness:
        warnings.append("Brightness is above the configured threshold.")
    if rules.min_contrast is not None and contrast < rules.min_contrast:
        warnings.append("Contrast is below the configured threshold.")
    if rules.min_edge_detail is not None and edge_detail < rules.min_edge_detail:
        warnings.append("Edge detail is below the configured threshold.")

    result["status"] = "invalid" if errors else "warning" if warnings else "ok"
    return result
