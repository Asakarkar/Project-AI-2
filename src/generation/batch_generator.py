"""Memory-efficient image-by-image CycleGAN and simulation generation."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.data.image_metadata import SUPPORTED_IMAGE_SUFFIXES, sha256_file
from src.generation.condition_manager import ConditionManager

if TYPE_CHECKING:
    from src.generation.image_generator import ImageGenerator

logger = logging.getLogger(__name__)
SIMULATION_CONDITIONS = (
    "low_illumination",
    "gamma_adjustment",
    "sensor_noise",
    "spatial_illumination",
    "vignette",
)
METADATA_FIELDS = (
    "source_image_id",
    "generated_image_id",
    "source_image_path",
    "source_relative_path",
    "source_filename",
    "generated_image_path",
    "generated_image_filename",
    "species",
    "domain",
    "source_dataset_split",
    "model_checkpoint",
    "model_checkpoint_sha256",
    "generation_timestamp",
    "generation_settings",
    "validation_status",
    "validation_details",
    "source_sha256",
    "generated_sha256",
    "original_coco_image_id",
    "original_coco_annotation_ids",
    "coco_lineage_available",
    "source_annotations",
    "source_class_ids",
    "source_dimensions",
    "generated_dimensions",
    "random_seed",
    "transformation_method",
    "transformation_condition",
    "source_checkpoint",
    "model_type",
    "geometry_preserved",
    "annotation_transfer_status",
    "annotation_review_status",
    "annotation_human_verified",
    "source_label_path",
    "source_label_sha256",
    "daytime_source_approval",
)
_JSON_METADATA_FIELDS = {
    "generation_settings",
    "validation_details",
    "original_coco_annotation_ids",
    "source_annotations",
    "source_class_ids",
    "source_dimensions",
    "generated_dimensions",
    "transformation_condition",
    "applied_conditions",
    "daytime_source_approval",
}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _atomic_image(image: Image.Image, path: Path, output_format: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=f".{output_format}",
        dir=path.parent,
    )
    os.close(descriptor)
    try:
        save_format = "JPEG" if output_format in {"jpg", "jpeg"} else output_format.upper()
        options = {"quality": 95} if save_format in {"JPEG", "WEBP"} else {}
        image.save(temporary_name, format=save_format, **options)
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _image_is_valid(path: Path, expected_size: tuple[int, int]) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return image.mode == "RGB" and image.size == expected_size
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError):
        return False


class BatchImageGenerator:
    """Generate images using a learned translator or pixel-only simulation."""

    def __init__(
        self,
        image_generator: ImageGenerator | None,
        output_dir: str | Path,
        *,
        output_format: str = "jpg",
        condition_manager: ConditionManager | None = None,
        mode: str = "cyclegan",
    ):
        normalized_format = output_format.lower().lstrip(".")
        if normalized_format not in {"jpg", "jpeg", "png", "webp"}:
            raise ValueError("output_format must be jpg, jpeg, png, or webp.")
        if mode not in {"cyclegan", "simulation"}:
            raise ValueError("mode must be 'cyclegan' or 'simulation'.")
        if mode == "cyclegan" and image_generator is None:
            raise ValueError("CycleGAN mode requires an image generator.")
        if mode == "simulation" and image_generator is not None:
            raise ValueError("Simulation mode must not load a CycleGAN generator.")
        self.generator = image_generator
        self.mode = mode
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_format = normalized_format
        self.condition_manager = condition_manager or ConditionManager()
        self.images_dir = self.output_dir / "images"
        self.metadata_dir = self.output_dir / "metadata"
        self.manifest_path = self.output_dir / "generation_manifest.csv"

    @staticmethod
    def _sources(input_path: Path) -> tuple[Path, list[Path]]:
        source = input_path.expanduser().resolve()
        if source.is_file():
            if source.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
                raise ValueError(f"Unsupported input image format: {source.suffix}")
            return source.parent, [source]
        if not source.is_dir():
            raise FileNotFoundError(f"Input image or directory does not exist: {source}")
        images = sorted(
            path.resolve()
            for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        )
        return source, images

    def _existing_metadata(self) -> dict[str, dict[str, Any]]:
        indexed: dict[str, dict[str, Any]] = {}
        if not self.metadata_dir.is_dir():
            return indexed
        for path in sorted(self.metadata_dir.glob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                logger.warning("Ignoring unreadable generation metadata %s: %s", path, error)
                continue
            if isinstance(record, dict) and record.get("generation_fingerprint"):
                indexed[record["generation_fingerprint"]] = record
        return indexed

    def _write_manifest(self) -> None:
        rows: list[dict[str, Any]] = []
        if self.metadata_dir.is_dir():
            for path in sorted(self.metadata_dir.glob("*.json")):
                try:
                    row = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as error:
                    logger.warning("Cannot include metadata %s in manifest: %s", path, error)
                    continue
                if isinstance(row, dict) and row.get("generated_image_id"):
                    rows.append(row)
        rows.sort(key=lambda row: str(row.get("generated_image_id", "")))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".generation_manifest.",
            suffix=".tmp",
            dir=self.output_dir,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=METADATA_FIELDS)
                writer.writeheader()
                for row in rows:
                    writer.writerow(
                        {
                            field: _canonical_json(row[field])
                            if field in _JSON_METADATA_FIELDS
                            else row.get(field, "")
                            for field in METADATA_FIELDS
                        }
                    )
            os.replace(temporary_name, self.manifest_path)
        finally:
            Path(temporary_name).unlink(missing_ok=True)

    def generate(
        self,
        input_path: str | Path,
        *,
        species: str | None = None,
        source_metadata_by_path: Mapping[str, Mapping[str, Any]] | None = None,
        conditions: list[str] | tuple[str, ...] | None = None,
        condition_settings: dict[str, float] | None = None,
        condition_variants: Sequence[Mapping[str, float]] | None = None,
        source_paths: Sequence[str | Path] | None = None,
        seed: int = 42,
        resume: bool = True,
        continue_on_error: bool = False,
        min_mean_luma: float = 18.0,
        min_std_luma: float = 6.0,
    ) -> dict[str, Any]:
        resolved_input = Path(input_path).expanduser().resolve()
        input_is_file = resolved_input.is_file()
        if source_paths is None:
            source_root, sources = self._sources(resolved_input)
        else:
            if self.mode != "simulation":
                raise ValueError("Explicit source paths are supported only in simulation mode.")
            if not resolved_input.is_dir():
                raise FileNotFoundError(f"Source root does not exist: {resolved_input}")
            source_root = resolved_input
            sources = [Path(path).expanduser().resolve() for path in source_paths]
            for source in sources:
                try:
                    source.relative_to(source_root)
                except ValueError as error:
                    raise ValueError(
                        f"Simulation source escapes its root: {source}"
                    ) from error
                if source.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
                    raise ValueError(f"Unsupported input image format: {source.suffix}")
                if not source.is_file():
                    raise FileNotFoundError(f"Source image does not exist: {source}")
            if len(set(sources)) != len(sources):
                raise ValueError("Simulation source paths must be unique.")
        if not sources:
            raise ValueError(f"No supported images found in input: {input_path}")
        if source_metadata_by_path is not None:
            missing_metadata = [
                str(source)
                for source in sources
                if str(source.resolve()) not in source_metadata_by_path
            ]
            if missing_metadata:
                raise ValueError(
                    "Source manifest does not describe every input image; first "
                    f"unmatched source: {missing_metadata[0]}"
                )
            if self.mode == "cyclegan":
                invalid_sources = [
                    str(source)
                    for source in sources
                    if str(
                        source_metadata_by_path[str(source.resolve())].get(
                            "domain", ""
                        )
                    ).lower()
                    != "day"
                    or str(
                        source_metadata_by_path[str(source.resolve())].get(
                            "dataset_split", ""
                        )
                    ).lower()
                    != "train"
                ]
                invalid_message = (
                    "Source-manifest generation is restricted to real daytime "
                    "training images"
                )
            else:
                invalid_sources = [
                    str(source)
                    for source in sources
                    if source_metadata_by_path[str(source.resolve())].get(
                        "dataset_split"
                    )
                    != "train"
                    or source_metadata_by_path[str(source.resolve())].get(
                        "manual_daytime_approval"
                    )
                    is not True
                    or not Path(
                        str(
                            source_metadata_by_path[str(source.resolve())].get(
                                "label_path", ""
                            )
                        )
                    ).is_file()
                ]
                invalid_message = (
                    "Simulation sources must be manually approved daytime training "
                    "images with an existing label file"
                )
            if invalid_sources:
                raise ValueError(
                    f"{invalid_message}: {invalid_sources[0]}"
                )
        if not input_is_file:
            try:
                self.output_dir.relative_to(source_root)
            except ValueError:
                pass
            else:
                raise ValueError(
                    "Synthetic output directory must be outside the input directory."
                )
        if seed < 0:
            raise ValueError("seed must be non-negative.")
        normalized_conditions = [str(name).strip().lower() for name in conditions or []]
        if self.mode == "simulation":
            if not normalized_conditions or len(set(normalized_conditions)) != len(
                normalized_conditions
            ):
                raise ValueError(
                    "Simulation mode requires a unique, non-empty list of simulation conditions."
                )
            unsupported = [
                name for name in normalized_conditions if name not in SIMULATION_CONDITIONS
            ]
            if unsupported:
                raise ValueError(
                    f"Unsupported simulation condition(s): {', '.join(unsupported)}"
                )
            if condition_variants is None or not condition_variants:
                raise ValueError("Simulation mode requires at least one intensity variant.")
            if resume:
                raise ValueError("Simulation output directories are never resumed or overwritten.")
            if self.output_dir.exists():
                raise FileExistsError(
                    f"Simulation output directory already exists: {self.output_dir}"
                )
            variants = [
                {str(key).strip().lower(): float(val) for key, val in variant.items()}
                for variant in condition_variants
            ]
            expected_keys = set(normalized_conditions)
            for variant in variants:
                if set(variant) != expected_keys:
                    raise ValueError(
                        "Each simulation variant must specify intensities for: "
                        f"{', '.join(normalized_conditions)}."
                    )
                for cond_name, intensity in variant.items():
                    max_limit = self.condition_manager.intensity_limits.get(
                        cond_name, 1.0
                    )
                    if (
                        not isinstance(intensity, (int, float))
                        or isinstance(intensity, bool)
                        or not math.isfinite(float(intensity))
                        or not 0.0 <= float(intensity) <= max_limit
                    ):
                        raise ValueError(
                            f"{cond_name} intensity must be in [0, {max_limit}]."
                        )
            if len({_canonical_json(item) for item in variants}) != len(variants):
                raise ValueError("Simulation intensity variants must be unique.")
        else:
            if condition_variants is not None or source_paths is not None:
                raise ValueError(
                    "Condition variants and explicit source paths are simulation-only."
                )
            variants = [dict(condition_settings or {})]
        if self.mode == "simulation" and source_metadata_by_path is None:
            raise ValueError("Simulation mode requires approved source metadata.")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        existing = self._existing_metadata() if resume else {}
        generated = 0
        skipped = 0
        failed: list[dict[str, str]] = []

        try:
            for source, settings in (
                (source, variant) for source in sources for variant in variants
            ):
                relative_source = source.relative_to(source_root).as_posix()
                try:
                    source_checksum = sha256_file(source)
                    source_metadata = (
                        source_metadata_by_path.get(str(source.resolve()), {})
                        if source_metadata_by_path
                        else {}
                    )
                    source_image_id = str(
                        source_metadata.get("source_image_id")
                        or hashlib.sha256(
                            f"{relative_source}\0{source_checksum}".encode("utf-8")
                        ).hexdigest()[:24]
                    )
                    source_seed = int(
                        hashlib.sha256(
                            (
                                f"{seed}\0{source_image_id}"
                                if self.mode == "cyclegan"
                                else (
                                    f"{seed}\0{source_image_id}\0"
                                    f"{_canonical_json(settings)}"
                                )
                            ).encode("utf-8")
                        ).hexdigest()[:8],
                        16,
                    )
                    with Image.open(source) as source_image:
                        source_image.load()
                        source_dimensions = list(source_image.size)
                    if self.mode == "simulation":
                        expected_source_checksum = str(
                            source_metadata.get("checksum") or ""
                        ).lower()
                        if expected_source_checksum != source_checksum:
                            raise ValueError(
                                f"Source checksum changed since approval: {source}"
                            )
                        label_path = Path(str(source_metadata.get("label_path", "")))
                        expected_label_checksum = str(
                            source_metadata.get("label_checksum") or ""
                        ).lower()
                        if (
                            not label_path.is_file()
                            or not expected_label_checksum
                            or sha256_file(label_path) != expected_label_checksum
                        ):
                            raise ValueError(
                                f"Prepared label is missing or changed since approval: "
                                f"{label_path}"
                            )
                        source_expected_dimensions = source_metadata.get(
                            "source_dimensions"
                        )
                        if source_expected_dimensions and list(
                            source_expected_dimensions
                        ) != source_dimensions:
                            raise ValueError(
                                f"Source dimensions changed since approval: {source}"
                            )
                        for annotation in source_metadata.get(
                            "source_annotations", []
                        ):
                            bbox = (
                                annotation.get("bbox_xyxy", [])
                                if isinstance(annotation, Mapping)
                                else []
                            )
                            if (
                                not isinstance(bbox, (list, tuple))
                                or len(bbox) != 4
                                or not all(
                                    isinstance(value, (int, float))
                                    and math.isfinite(value)
                                    for value in bbox
                                )
                                or not (
                                    0 <= bbox[0] < bbox[2] <= source_dimensions[0]
                                    and 0 <= bbox[1] < bbox[3] <= source_dimensions[1]
                                )
                            ):
                                raise ValueError(
                                    f"Source annotation is outside image boundaries: {source}"
                                )
                        generation_settings = {
                            "translation": "simulated_low_light",
                            "translation_method": "simulated_low_light",
                            "geometry_mode": "identity",
                            "resolution": 0,
                            "resize_mode": "identity",
                            "output_format": self.output_format,
                            "device": "cpu",
                            "amp_enabled": False,
                            "conditions": normalized_conditions,
                            "condition_settings": settings,
                            "condition_application": "pixel_simulation",
                            "seed": source_seed,
                            "selection_seed": source_metadata.get("selection_seed"),
                            "source_dimensions": source_dimensions,
                        }
                    else:
                        assert self.generator is not None
                        generation_settings = {
                            "translation": "day_to_night",
                            "translation_method": "learned_cycle_gan",
                            "resolution": self.generator.resolution,
                            "resize_mode": self.generator.resize_mode,
                            "output_format": self.output_format,
                            "device": str(self.generator.device),
                            "amp_enabled": self.generator.amp_enabled,
                            "conditions": normalized_conditions,
                            "condition_settings": settings,
                            "condition_application": (
                                "simulated_post_generation"
                                if normalized_conditions
                                else "none"
                            ),
                            "seed": source_seed,
                        }
                    fingerprint_payload = {
                        "source_image_id": source_image_id,
                        "processed_source_sha256": source_checksum,
                        "checkpoint_sha256": (
                            self.generator.checkpoint_sha256
                            if self.generator is not None
                            else None
                        ),
                        "generation_settings": generation_settings,
                    }
                    fingerprint = hashlib.sha256(
                        _canonical_json(fingerprint_payload).encode("utf-8")
                    ).hexdigest()
                    output_id = hashlib.sha256(
                        fingerprint.encode("ascii")
                    ).hexdigest()[:24]
                    image_name = (
                        f"{output_id}__{source.stem}.{self.output_format}"
                    )
                    output_path = self.images_dir / image_name
                    metadata_path = self.metadata_dir / f"{output_id}.json"
                    expected_size = (
                        tuple(source_dimensions)
                        if self.mode == "simulation"
                        else (self.generator.resolution, self.generator.resolution)
                    )

                    previous = existing.get(fingerprint)
                    if (
                        previous
                        and resume
                        and Path(str(previous.get("generated_image_path", ""))).is_file()
                        and _image_is_valid(
                            Path(previous["generated_image_path"]), expected_size
                        )
                    ):
                        skipped += 1
                        continue
                    metadata_path.unlink(missing_ok=True)

                    try:
                        with Image.open(source) as source_image:
                            source_image.load()
                            if self.mode == "simulation":
                                generated_image, applied_conditions = (
                                    self.condition_manager.apply(
                                        source_image.convert("RGB"),
                                        normalized_conditions,
                                        settings=settings,
                                        seed=source_seed,
                                    )
                                )
                            else:
                                assert self.generator is not None
                                generated_image = self.generator.translate(source_image)
                                generated_image, applied_conditions = (
                                    self.condition_manager.apply(
                                        generated_image,
                                        normalized_conditions,
                                        settings=settings,
                                        seed=source_seed,
                                    )
                                )
                        if self.mode == "simulation" and generated_image.size != tuple(
                            source_dimensions
                        ):
                            raise RuntimeError(
                                "Low-light simulation changed source image dimensions."
                            )
                        luma_stats: dict[str, Any] | None = None
                        safeguard_flagged = False
                        safeguard_reasons: list[str] = []
                        if self.mode == "simulation":
                            gray_arr = np.asarray(
                                generated_image.convert("L"), dtype=np.float32
                            )
                            mean_luma = float(gray_arr.mean())
                            std_luma = float(gray_arr.std())
                            luma_stats = {
                                "mean_luma": round(mean_luma, 3),
                                "std_luma": round(std_luma, 3),
                                "min_mean_luma": min_mean_luma,
                                "min_std_luma": min_std_luma,
                            }
                            if mean_luma < min_mean_luma:
                                safeguard_flagged = True
                                safeguard_reasons.append(
                                    f"mean_luma {mean_luma:.2f} < {min_mean_luma:.2f}"
                                )
                            if std_luma < min_std_luma:
                                safeguard_flagged = True
                                safeguard_reasons.append(
                                    f"std_luma {std_luma:.2f} < {min_std_luma:.2f}"
                                )
                        if not _image_is_valid_image(generated_image, expected_size):
                            raise RuntimeError(
                                "Generated image failed in-memory integrity checks."
                            )
                        _atomic_image(generated_image, output_path, self.output_format)
                        if not _image_is_valid(output_path, expected_size):
                            raise RuntimeError(
                                f"Saved image failed validation: {output_path}"
                            )
                        if (
                            self.mode == "simulation"
                            and sha256_file(source) != source_checksum
                        ):
                            raise RuntimeError(
                                f"Source image changed during simulation: {source}"
                            )
                        if (
                            self.mode == "simulation"
                            and sha256_file(label_path) != expected_label_checksum
                        ):
                            raise RuntimeError(
                                f"Prepared label changed during simulation: {label_path}"
                            )
                    except (OSError, ValueError, RuntimeError, FloatingPointError):
                        output_path.unlink(missing_ok=True)
                        metadata_path.unlink(missing_ok=True)
                        raise

                    timestamp = datetime.now(timezone.utc).isoformat()
                    source_annotations = source_metadata.get(
                        "source_annotations", []
                    )
                    source_class_ids = [
                        {
                            "class_name": annotation.get("class_name"),
                            "coco_category_id": annotation.get("source_class_id"),
                            "yolo_class_id": annotation.get("yolo_class_id"),
                        }
                        for annotation in source_annotations
                        if isinstance(annotation, Mapping)
                    ]
                    source_checkpoint = (
                        str(self.generator.checkpoint_path)
                        if self.generator is not None
                        else None
                    )
                    metadata = {
                        "source_image_id": source_image_id,
                        "generated_image_id": output_id,
                        "source_image_path": str(
                            source_metadata.get("source_image_absolute_path") or source
                        ),
                        "source_relative_path": str(
                            source_metadata.get("image_path") or relative_source
                        ),
                        "source_label_path": source_metadata.get("label_path"),
                        "source_label_sha256": source_metadata.get(
                            "label_checksum"
                        ),
                        "daytime_source_approval": source_metadata.get(
                            "daytime_source_approval"
                        ),
                        "source_filename": source.name,
                        "source_sha256": str(
                            source_metadata.get("checksum") or source_checksum
                        ),
                        "processed_source_sha256": source_checksum,
                        "generated_sha256": sha256_file(output_path),
                        "generated_image_path": str(output_path),
                        "generated_image_filename": output_path.name,
                        "species": source_metadata.get("species") or species,
                        "domain": (
                            "unknown"
                            if self.mode == "simulation"
                            else source_metadata.get("domain") or "unknown"
                        ),
                        "source_dataset_split": source_metadata.get(
                            "dataset_split", ""
                        ),
                        "model_checkpoint": source_checkpoint,
                        "model_checkpoint_sha256": (
                            self.generator.checkpoint_sha256
                            if self.generator is not None
                            else None
                        ),
                        "source_checkpoint": source_checkpoint,
                        "model_type": (
                            "pixel_simulation"
                            if self.mode == "simulation"
                            else "cycle_gan"
                        ),
                        "generation_timestamp": timestamp,
                        "generation_settings": generation_settings,
                        "applied_conditions": applied_conditions,
                        "transformation_method": (
                            "simulated_low_light"
                            if self.mode == "simulation"
                            else "learned_cycle_gan"
                        ),
                        "transformation_condition": (
                            normalized_conditions
                            if self.mode == "simulation"
                            else []
                        ),
                        "original_coco_image_id": source_metadata.get(
                            "original_coco_image_id"
                        ),
                        "original_coco_annotation_ids": source_metadata.get(
                            "original_coco_annotation_ids", []
                        ),
                        "coco_lineage_available": source_metadata.get(
                            "coco_lineage_available", False
                        ),
                        "source_annotations": source_annotations,
                        "source_class_ids": source_class_ids,
                        "source_dimensions": source_dimensions,
                        "generated_dimensions": list(generated_image.size),
                        "random_seed": source_metadata.get("selection_seed"),
                        "geometry_preserved": self.mode == "simulation",
                        "annotation_transfer_status": (
                            "pending_visual_review"
                            if self.mode == "simulation"
                            else "not_evaluated"
                        ),
                        "annotation_review_status": (
                            "pending"
                            if self.mode == "simulation"
                            else "not_reviewed"
                        ),
                        "annotation_human_verified": False,
                        "validation_status": (
                            "manual_review_excessive_darkness"
                            if self.mode == "simulation" and safeguard_flagged
                            else (
                                "image_integrity_passed_semantics_pending"
                                if self.mode == "simulation"
                                else "image_integrity_passed_species_unverified"
                            )
                        ),
                        "validation_details": {
                            "file_decodes": True,
                            "dimensions": list(generated_image.size),
                            "color_mode": generated_image.mode,
                            "species_consistency": "not_evaluated",
                            "animal_geometry": (
                                "identity_transform"
                                if self.mode == "simulation"
                                else "not_evaluated"
                            ),
                            "annotation_review": (
                                "pending"
                                if self.mode == "simulation"
                                else "not_evaluated"
                            ),
                            "learned_condition_controls": (
                                "not_applicable_pixel_simulation"
                                if self.mode == "simulation"
                                else "not_provided_by_standard_cyclegan"
                            ),
                            **(
                                {
                                    "quality_safeguard_flagged": safeguard_flagged,
                                    "quality_safeguard_reasons": safeguard_reasons,
                                    "luma_stats": luma_stats,
                                    "intensity_limits": dict(
                                        self.condition_manager.intensity_limits
                                    ),
                                }
                                if self.mode == "simulation"
                                else {}
                            ),
                        },
                        "generation_fingerprint": fingerprint,
                    }
                    _atomic_json(metadata_path, metadata)
                    if self.mode == "simulation":
                        try:
                            saved_metadata = json.loads(
                                metadata_path.read_text(encoding="utf-8")
                            )
                            verified = (
                                saved_metadata.get("generated_image_id") == output_id
                                and saved_metadata.get("generated_dimensions")
                                == source_dimensions
                                and saved_metadata.get("annotation_review_status")
                                == "pending"
                                and sha256_file(output_path)
                                == saved_metadata.get("generated_sha256")
                            )
                        except (OSError, json.JSONDecodeError):
                            verified = False
                        if not verified:
                            output_path.unlink(missing_ok=True)
                            metadata_path.unlink(missing_ok=True)
                            raise RuntimeError(
                                f"Generated metadata failed verification: {metadata_path}"
                            )
                    existing[fingerprint] = metadata
                    generated += 1
                except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
                    failed.append(
                        {
                            "source_image_path": str(source),
                            "error": str(error),
                        }
                    )
                    logger.error("Generation failed for %s: %s", source, error)
                    if not continue_on_error:
                        raise
        finally:
            self._write_manifest()

        return {
            "input": str(Path(input_path).expanduser().resolve()),
            "output_dir": str(self.output_dir),
            "manifest": str(self.manifest_path),
            "generated_count": generated,
            "skipped_count": skipped,
            "failed_count": len(failed),
            "failures": failed,
            "resume_enabled": resume,
        }


def _image_is_valid_image(
    image: Image.Image, expected_size: tuple[int, int]
) -> bool:
    return (
        image.mode == "RGB"
        and image.size == expected_size
    )
