"""Non-destructive RGB image preprocessing with optional content-addressed cache."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.data.image_metadata import sha256_file

logger = logging.getLogger(__name__)
SUPPORTED_OUTPUT_FORMATS = {".jpg", ".jpeg", ".png", ".webp"}


class PreprocessingError(ValueError):
    """Raised when an image cannot be read or processed."""


@dataclass(frozen=True)
class PreprocessingConfig:
    resolution: int = 256
    resize_mode: str = "letterbox"
    normalization: str = "minus_one_one"
    cache_enabled: bool = False
    cache_dir: Path | None = None
    fill_color: tuple[int, int, int] = (0, 0, 0)


class ImagePreprocessor:
    """Convert, resize, normalize, and optionally cache images.

    The source is opened read-only. Cache and preprocessed outputs are written
    only under caller-provided output directories.
    """

    def __init__(
        self,
        resolution: int = 256,
        resize_mode: str = "letterbox",
        normalization: str = "minus_one_one",
        *,
        cache_enabled: bool = False,
        cache_dir: str | Path | None = None,
        fill_color: tuple[int, int, int] = (0, 0, 0),
    ):
        if resolution <= 0:
            raise ValueError("resolution must be a positive integer.")
        if resize_mode not in {"letterbox", "center_crop", "stretch"}:
            raise ValueError(
                "resize_mode must be 'letterbox', 'center_crop', or 'stretch'."
            )
        if normalization not in {"minus_one_one", "zero_one", "none"}:
            raise ValueError(
                "normalization must be 'minus_one_one', 'zero_one', or 'none'."
            )
        if len(fill_color) != 3 or any(not 0 <= channel <= 255 for channel in fill_color):
            raise ValueError("fill_color must contain three integer RGB channels.")
        if cache_enabled and cache_dir is None:
            raise ValueError("cache_dir is required when disk caching is enabled.")

        self.config = PreprocessingConfig(
            resolution=resolution,
            resize_mode=resize_mode,
            normalization=normalization,
            cache_enabled=cache_enabled,
            cache_dir=Path(cache_dir).expanduser() if cache_dir is not None else None,
            fill_color=fill_color,
        )

    def _resize_rgb(self, image: Image.Image) -> Image.Image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        target = self.config.resolution
        size = (target, target)
        resampling = Image.Resampling.LANCZOS

        if self.config.resize_mode == "stretch":
            return image.resize(size, resampling)

        if self.config.resize_mode == "letterbox":
            source_width, source_height = image.size
            scale = min(target / source_width, target / source_height)
            resized = image.resize(
                (
                    max(1, round(source_width * scale)),
                    max(1, round(source_height * scale)),
                ),
                resampling,
            )
            canvas = Image.new("RGB", size, self.config.fill_color)
            offset = (
                (target - resized.width) // 2,
                (target - resized.height) // 2,
            )
            canvas.paste(resized, offset)
            return canvas

        source_width, source_height = image.size
        scale = max(target / source_width, target / source_height)
        resized = image.resize(
            (
                max(target, round(source_width * scale)),
                max(target, round(source_height * scale)),
            ),
            resampling,
        )
        left = (resized.width - target) // 2
        top = (resized.height - target) // 2
        return resized.crop((left, top, left + target, top + target))

    def _cache_key(self, source_path: Path) -> str:
        payload = {
            "source_sha256": sha256_file(source_path),
            "resolution": self.config.resolution,
            "resize_mode": self.config.resize_mode,
            "fill_color": self.config.fill_color,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def _save_cache(self, cache_path: Path, image: Image.Image) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{cache_path.stem}.",
            suffix=".npy",
            dir=cache_path.parent,
        )
        try:
            with os.fdopen(descriptor, "wb") as file:
                np.save(file, np.asarray(image, dtype=np.uint8), allow_pickle=False)
            os.replace(temporary_name, cache_path)
        except OSError:
            Path(temporary_name).unlink(missing_ok=True)
            raise

    def _load_resized_rgb(self, source_path: Path) -> Image.Image:
        cache_path: Path | None = None
        if self.config.cache_enabled:
            assert self.config.cache_dir is not None
            try:
                cache_key = self._cache_key(source_path)
            except OSError as error:
                raise PreprocessingError(
                    f"Cannot access source image {source_path}: {error}"
                ) from error
            cache_path = self.config.cache_dir / f"{cache_key}.npy"
            if cache_path.is_file():
                try:
                    cached = np.load(cache_path, allow_pickle=False)
                    expected = (self.config.resolution, self.config.resolution, 3)
                    if cached.shape == expected and cached.dtype == np.uint8:
                        return Image.fromarray(cached)
                    logger.warning("Ignoring malformed preprocessing cache: %s", cache_path)
                except (OSError, ValueError) as error:
                    logger.warning("Ignoring unreadable preprocessing cache %s: %s", cache_path, error)

        try:
            with Image.open(source_path) as source:
                resized = self._resize_rgb(source)
        except (
            OSError,
            ValueError,
            SyntaxError,
            UnidentifiedImageError,
            Image.DecompressionBombError,
        ) as error:
            raise PreprocessingError(f"Cannot preprocess image {source_path}: {error}") from error

        if cache_path is not None:
            self._save_cache(cache_path, resized)
        return resized

    def process_image(self, image: Image.Image) -> np.ndarray:
        """Return normalized float32 RGB pixels in HWC order."""
        resized = self._resize_rgb(image)
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
        if self.config.normalization == "minus_one_one":
            pixels = pixels * 2.0 - 1.0
        elif self.config.normalization == "none":
            pixels *= 255.0
        return pixels.astype(np.float32, copy=False)

    def process_path(self, image_path: str | Path) -> np.ndarray:
        """Read a source or cached image and return normalized RGB pixels."""
        path = Path(image_path)
        resized = self._load_resized_rgb(path)
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
        if self.config.normalization == "minus_one_one":
            pixels = pixels * 2.0 - 1.0
        elif self.config.normalization == "none":
            pixels *= 255.0
        return pixels.astype(np.float32, copy=False)

    def save_processed(
        self,
        source_path: str | Path,
        output_path: str | Path,
        *,
        output_format: str | None = None,
    ) -> Path:
        """Save resized RGB pixels atomically without modifying the source."""
        source = Path(source_path)
        output = Path(output_path)
        if source.resolve() == output.resolve():
            raise ValueError("Processed output must not overwrite the source image.")
        format_name = output_format or output.suffix.lower().lstrip(".")
        format_name = format_name.lower().lstrip(".")
        if f".{format_name}" not in SUPPORTED_OUTPUT_FORMATS:
            raise ValueError(f"Unsupported output image format: {format_name}")
        expected_suffixes = {
            "jpg": {".jpg", ".jpeg"},
            "jpeg": {".jpg", ".jpeg"},
            "png": {".png"},
            "webp": {".webp"},
        }
        if output.suffix and output.suffix.lower() not in expected_suffixes[format_name]:
            raise ValueError(
                f"Output suffix {output.suffix} does not match image format {format_name}."
            )
        processed = self._load_resized_rgb(source)
        output.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{output.stem}.",
            suffix=output.suffix or f".{format_name}",
            dir=output.parent,
        )
        os.close(descriptor)
        try:
            options: dict[str, Any] = {}
            save_format = format_name.upper()
            if save_format == "JPG":
                save_format = "JPEG"
            if save_format in {"JPEG", "WEBP"}:
                options["quality"] = 95
            processed.save(temporary_name, format=save_format, **options)
            os.replace(temporary_name, output)
        except (OSError, ValueError) as error:
            Path(temporary_name).unlink(missing_ok=True)
            raise PreprocessingError(
                f"Cannot write processed image {output}: {error}"
            ) from error
        return output


def _safe_split_name(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    aliases = {
        "train": "train",
        "training": "train",
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test",
    }
    return aliases.get(normalized, "unassigned")


def _safe_domain_name(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    if normalized in {"day", "daytime", "diurnal"}:
        return "day"
    if normalized in {"night", "nighttime", "nocturnal"}:
        return "night"
    return "unknown"


def preprocess_records(
    records: list[dict[str, Any]],
    input_root: str | Path,
    output_root: str | Path,
    preprocessor: ImagePreprocessor,
    *,
    workers: int = 0,
    quality_config: Any = None,
    output_format: str = "png",
) -> dict[str, Any]:
    """Preprocess source records into split/domain folders without moving inputs."""
    from concurrent.futures import ThreadPoolExecutor

    from src.data.image_quality import inspect_image_quality

    if workers < 0:
        raise ValueError("workers must be non-negative.")
    normalized_format = output_format.lower().lstrip(".")
    if f".{normalized_format}" not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(f"Unsupported output image format: {output_format}")
    source_root = Path(input_root).resolve()
    destination_root = Path(output_root).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Dataset input directory does not exist: {source_root}")
    try:
        destination_root.relative_to(source_root)
    except ValueError:
        pass
    else:
        raise ValueError("Processed output directory must be outside the source dataset.")
    if preprocessor.config.cache_enabled and preprocessor.config.cache_dir is not None:
        try:
            preprocessor.config.cache_dir.resolve().relative_to(source_root)
        except ValueError:
            pass
        else:
            raise ValueError("Preprocessing cache must be outside the source dataset.")
    selected_records: list[dict[str, Any]] = []
    for record in records:
        if record.get("is_synthetic") or record.get("source_image_path"):
            raise ValueError(
                "Preprocessing requires source images only; synthetic descendants must remain training-only."
            )
        selected_records.append(record)

    def process_one(record: dict[str, Any]) -> dict[str, Any]:
        relative = Path(str(record["image_path"]))
        source_path = (source_root / relative).resolve()
        try:
            source_path.relative_to(source_root)
        except ValueError as error:
            raise PreprocessingError(
                f"Image path escapes dataset root: {record['image_path']}"
            ) from error

        quality = inspect_image_quality(source_path, quality_config)
        result = dict(record)
        result["source_dataset_root"] = str(source_root)
        result["source_image_absolute_path"] = str(source_path)
        result["source_image_id"] = hashlib.sha256(
            f"{record['image_path']}\0{record.get('checksum') or ''}".encode("utf-8")
        ).hexdigest()[:24]
        result["quality_status"] = quality["status"]
        result["quality_errors"] = "; ".join(quality["errors"])
        result["quality_warnings"] = "; ".join(quality["warnings"])
        result["processed_image_path"] = None
        result["processing_status"] = "invalid" if quality["errors"] else "processed"
        if quality["errors"]:
            return result

        split = _safe_split_name(record.get("dataset_split"))
        domain = _safe_domain_name(record.get("domain"))
        relative_id = Path(str(record["image_path"])).as_posix()
        unique_id = hashlib.sha256(relative_id.encode("utf-8")).hexdigest()[:12]
        filename = f"{unique_id}_{Path(relative_id).stem}.{normalized_format}"
        output_path = destination_root / split / domain / filename
        preprocessor.save_processed(
            source_path, output_path, output_format=normalized_format
        )
        result["processed_image_path"] = output_path.relative_to(destination_root).as_posix()
        return result

    if workers:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            processed = list(executor.map(process_one, selected_records))
    else:
        processed = [process_one(record) for record in selected_records]
    processed.sort(key=lambda item: str(item.get("image_path", "")))

    quality_report = [
        {
            "image_path": record.get("image_path"),
            "status": record.get("quality_status"),
            "processing_status": record.get("processing_status"),
            "errors": record.get("quality_errors"),
            "warnings": record.get("quality_warnings"),
        }
        for record in processed
    ]
    return {
        "records": processed,
        "quality_report": quality_report,
        "processed_count": sum(
            record["processing_status"] == "processed" for record in processed
        ),
        "rejected_count": sum(
            record["processing_status"] != "processed" for record in processed
        ),
        "output_root": str(destination_root),
    }
