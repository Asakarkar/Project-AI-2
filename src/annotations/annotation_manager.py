"""Prepare leakage-safe real and synthetic detection datasets in YOLO format."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageOps, UnidentifiedImageError

from src.annotations.box_validator import (
    parse_yolo_text,
    transform_box_to_square,
)
from src.annotations.coco_parser import parse_coco_annotations
from src.annotations.types import ImageAnnotations, ObjectAnnotation
from src.annotations.visualizer import visualize_annotations
from src.annotations.yolo_converter import read_yolo_label, write_yolo_label
from src.data.adapters.base_adapter import DatasetStructure
from src.data.adapters.yolo_adapter import YoloAdapter
from src.data.dataset_inspector import inspect_dataset
from src.data.dataset_splitter import (
    DEFAULT_GROUP_FIELDS,
    DatasetSplitError,
    split_dataset,
)
from src.data.dataset_validator import validate_dataset
from src.data.preprocessor import ImagePreprocessor

_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "test": "test",
}


def _normalize_split(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized in _SPLIT_ALIASES:
        return _SPLIT_ALIASES[normalized]
    if normalized.startswith("train"):
        return "train"
    if normalized.startswith(("val", "valid")):
        return "validation"
    if normalized.startswith("test"):
        return "test"
    return None


def _load_class_mapping(path: str | Path | None) -> dict[str, str]:
    if path is None:
        return {}
    mapping_path = Path(path).expanduser().resolve()
    try:
        document = yaml.safe_load(mapping_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"Cannot read class mapping {mapping_path}: {error}") from error
    if isinstance(document, dict) and "mapping" in document:
        document = document["mapping"]
    if not isinstance(document, dict):
        raise ValueError("Class mapping must be a YAML mapping of source to target names.")
    mapping: dict[str, str] = {}
    for source, target in document.items():
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Class mapping source names must be non-empty strings.")
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"Class mapping target for {source!r} must be a string.")
        mapping[source.strip().casefold()] = target.strip()
    return mapping


def _mapped_name(name: str, class_mapping: dict[str, str]) -> str:
    return class_mapping.get(name.strip().casefold(), name.strip())


def _record_label_metadata(record: dict[str, Any]) -> list[str]:
    value = record.get("species")
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    if isinstance(value, (list, tuple)):
        return sorted(
            {str(item).strip() for item in value if str(item).strip()},
            key=str.casefold,
        )
    return []


def _parse_real_annotations(
    root: Path,
    structure: DatasetStructure,
    inspection: dict[str, Any],
) -> tuple[dict[str, ImageAnnotations], list[dict[str, Any]], list[str]]:
    records: dict[str, ImageAnnotations] = {}
    issues: list[dict[str, Any]] = []
    image_records = {
        record["image_path"]: record for record in inspection["records"]
    }

    if structure.dataset_format == "coco_detection":
        coco_document = inspection["metadata"].get("coco_document")
        try:
            records, parse_issues = parse_coco_annotations(
                root,
                coco_document,
                image_index=image_records,
            )
        except ValueError as error:
            return {}, issues, [str(error)]
        for issue in parse_issues:
            issues.append({"type": "coco_reference_error", "message": issue})
        for path, annotation in records.items():
            image_record = image_records.get(path)
            if image_record:
                annotation.dataset_split = (
                    image_record.get("dataset_split") or annotation.dataset_split
                )
        categories = (coco_document or {}).get("categories", [])
        categories = sorted(
            categories,
            key=lambda category: (
                0,
                category["id"],
            )
            if isinstance(category.get("id"), int)
            and not isinstance(category.get("id"), bool)
            else (1, str(category.get("id", "")).casefold()),
        )
        return (
            records,
            issues,
            [
                category["name"]
                for category in categories
                if isinstance(category.get("name"), str)
            ],
        )

    if structure.dataset_format == "yolo_detection":
        adapter = YoloAdapter(root, structure)
        label_paths = {
            path: adapter.label_path(root / Path(path))
            for path in image_records
        }
        unsafe_label_paths: set[str] = set()
        for path, label_path in label_paths.items():
            try:
                label_path.resolve().relative_to(root.resolve())
            except ValueError:
                unsafe_label_paths.add(path)
                issues.append(
                    {
                        "type": "invalid_annotation_reference",
                        "image_path": path,
                        "annotation_path": str(label_path),
                        "message": "YOLO label path escapes the dataset root.",
                    }
                )
        class_names = list(adapter.class_names)
        if not class_names:
            observed_ids: set[int] = set()
            for image_path, label_path in label_paths.items():
                if image_path in unsafe_label_paths:
                    continue
                if not label_path.is_file():
                    continue
                try:
                    for line in label_path.read_text(encoding="utf-8").splitlines():
                        parts = line.split()
                        if parts:
                            try:
                                class_id = int(parts[0])
                            except ValueError:
                                continue
                            if 0 <= class_id <= 10000:
                                observed_ids.add(class_id)
                except (OSError, UnicodeError) as error:
                    issues.append(
                        {
                            "type": "invalid_annotation_file",
                            "annotation_path": str(label_path),
                            "message": str(error),
                        }
                    )
            class_names = [
                f"class_{class_id}"
                for class_id in range(max(observed_ids, default=-1) + 1)
            ]
        for path, image_record in image_records.items():
            label_path = label_paths[path]
            annotation = ImageAnnotations(
                image_path=path,
                width=int(image_record.get("image_width") or 0),
                height=int(image_record.get("image_height") or 0),
                image_labels=_record_label_metadata(image_record),
                annotation_present=label_path.is_file(),
                annotation_format="yolo",
                dataset_split=image_record.get("dataset_split"),
            )
            if path in unsafe_label_paths:
                annotation.errors.append("YOLO annotation path escapes the dataset root.")
            elif label_path.is_file():
                annotation.boxes, annotation.errors = read_yolo_label(
                    label_path,
                    class_names,
                    annotation.width,
                    annotation.height,
                )
            records[path] = annotation
        return records, issues, class_names

    for path, image_record in image_records.items():
        records[path] = ImageAnnotations(
            image_path=path,
            width=int(image_record.get("image_width") or 0),
            height=int(image_record.get("image_height") or 0),
            image_labels=_record_label_metadata(image_record),
            annotation_present=False,
            annotation_format="image_level",
            dataset_split=image_record.get("dataset_split"),
        )
    return records, issues, []


def _assign_real_splits(
    source_records: list[dict[str, Any]],
    split_fractions: dict[str, float],
    seed: int,
    group_fields: tuple[str, ...],
) -> dict[str, str]:
    explicit = {
        record["image_path"]: _normalize_split(record.get("dataset_split"))
        for record in source_records
    }
    unknown = [
        record["dataset_split"]
        for record in source_records
        if record.get("dataset_split") not in (None, "")
        and _normalize_split(record.get("dataset_split")) is None
    ]
    if unknown:
        raise DatasetSplitError(
            "Unrecognized explicit dataset split labels: "
            f"{sorted(set(map(str, unknown)))}"
        )
    if any(value is not None for value in explicit.values()):
        if any(value is None for value in explicit.values()):
            raise DatasetSplitError(
                "Some source images have explicit splits while others do not. "
                "Provide splits for every image or remove the partial split metadata."
            )
        groups = split_dataset(
            source_records,
            fractions={"train": 1.0, "validation": 0.0, "test": 0.0},
            seed=seed,
            group_fields=group_fields,
        )["records"]
        split_by_group: dict[str, set[str]] = defaultdict(set)
        for row in groups:
            split_by_group[row["split_group"]].add(explicit[row["image_path"]] or "")
        conflicts = [group for group, splits in split_by_group.items() if len(splits) > 1]
        if conflicts:
            raise DatasetSplitError(
                "Explicit train/validation/test splits divide related images into "
                f"different partitions ({len(conflicts)} conflicting groups)."
            )
        return {path: split or "train" for path, split in explicit.items()}

    result = split_dataset(
        source_records,
        fractions=split_fractions,
        seed=seed,
        group_fields=group_fields,
    )
    return {
        row["image_path"]: row["dataset_split"] for row in result["records"]
    }


def validate_synthetic_geometry(
    source_path: str | Path,
    generated_path: str | Path,
    *,
    resolution: int,
    resize_mode: str,
    source_boxes: list[tuple[float, float, float, float]] | None = None,
    source_width: int | None = None,
    source_height: int | None = None,
    minimum_matches: int = 8,
    tolerance_fraction: float = 0.02,
) -> dict[str, Any]:
    """Conservatively compare ORB feature geometry after matching preprocessing."""
    if minimum_matches < 3 or not 0 <= tolerance_fraction < 1:
        raise ValueError("Invalid synthetic geometry validation thresholds.")
    result: dict[str, Any] = {
        "status": "manual_review",
        "method": "ORB feature matching with RANSAC partial-affine estimate",
        "match_count": 0,
        "inlier_count": 0,
        "scale": None,
        "rotation_degrees": None,
        "translation_pixels": None,
    }
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        result["reason"] = f"OpenCV geometry validation is unavailable: {error}"
        return result
    preprocessor = ImagePreprocessor(
        resolution=resolution,
        resize_mode=resize_mode,
        normalization="none",
    )
    try:
        source = np.clip(preprocessor.process_path(source_path), 0, 255).astype(
            np.uint8
        )
        with Image.open(generated_path) as opened:
            generated_image = ImageOps.exif_transpose(opened).convert("RGB")
            if generated_image.size != (resolution, resolution):
                result["reason"] = "Generated image dimensions differ from checkpoint resolution."
                return result
            generated = np.asarray(generated_image, dtype=np.uint8)
    except (
        OSError,
        ValueError,
        SyntaxError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
    ) as error:
        result["reason"] = f"Cannot compare source/generated geometry: {error}"
        return result

    source_gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    generated_gray = cv2.cvtColor(generated, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    source_gray = clahe.apply(source_gray)
    generated_gray = clahe.apply(generated_gray)
    detector = cv2.ORB_create(nfeatures=1200, fastThreshold=7)
    source_points, source_descriptors = detector.detectAndCompute(source_gray, None)
    generated_points, generated_descriptors = detector.detectAndCompute(
        generated_gray, None
    )
    if source_descriptors is None or generated_descriptors is None:
        result["reason"] = "Insufficient ORB features to assess alignment."
        return result
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    try:
        pairs = matcher.knnMatch(source_descriptors, generated_descriptors, k=2)
    except cv2.error as error:
        result["reason"] = f"OpenCV feature matching failed: {error}"
        return result
    matches = []
    for pair in pairs:
        if len(pair) >= 2 and pair[0].distance < 0.75 * pair[1].distance:
            matches.append(pair[0])
    result["match_count"] = len(matches)
    if len(matches) < minimum_matches:
        result["reason"] = (
            f"Only {len(matches)} reliable feature matches; "
            f"{minimum_matches} are required."
        )
        return result
    source_coordinates = np.float32(
        [source_points[match.queryIdx].pt for match in matches]
    )
    generated_coordinates = np.float32(
        [generated_points[match.trainIdx].pt for match in matches]
    )
    try:
        transform, inliers = cv2.estimateAffinePartial2D(
            source_coordinates,
            generated_coordinates,
            method=cv2.RANSAC,
            ransacReprojThreshold=max(1.0, resolution * tolerance_fraction / 2),
            maxIters=2000,
            confidence=0.99,
        )
    except cv2.error as error:
        result["reason"] = f"OpenCV global affine estimation failed: {error}"
        return result
    inlier_count = int(inliers.sum()) if inliers is not None else 0
    result["inlier_count"] = inlier_count
    if transform is None or inlier_count < minimum_matches:
        result["reason"] = "Feature matches did not support a stable affine estimate."
        return result

    scale = math.hypot(float(transform[0, 0]), float(transform[1, 0]))
    rotation = math.degrees(
        math.atan2(float(transform[1, 0]), float(transform[0, 0]))
    )
    translation = math.hypot(float(transform[0, 2]), float(transform[1, 2]))
    result.update(
        {
            "scale": scale,
            "rotation_degrees": rotation,
            "translation_pixels": translation,
        }
    )
    inlier_ratio = inlier_count / len(matches)
    max_shift = resolution * tolerance_fraction
    if (
        inlier_ratio >= 0.35
        and abs(scale - 1.0) <= tolerance_fraction
        and abs(rotation) <= max(1.0, tolerance_fraction * 50)
        and translation <= max_shift
    ):
        result["status"] = "geometry_preserved"
        result["reason"] = "Feature alignment is consistent with unchanged global geometry."
    else:
        result["status"] = "geometry_changed"
        result["reason"] = "Feature alignment indicates a non-trivial geometry change."
        return result
    if not source_boxes:
        return result
    if not source_width or not source_height:
        result["status"] = "manual_review"
        result["reason"] = "Source dimensions are required for per-animal geometry checks."
        return result

    per_box: list[dict[str, Any]] = []
    for box_index, source_box in enumerate(source_boxes):
        try:
            x_min, y_min, x_max, y_max = transform_box_to_square(
                source_box,
                source_width,
                source_height,
                resolution,
                resize_mode,
            )
        except ValueError as error:
            result["status"] = "manual_review"
            result["reason"] = f"Cannot align source box {box_index}: {error}"
            return result
        margin_x = max(3.0, (x_max - x_min) * 0.15)
        margin_y = max(3.0, (y_max - y_min) * 0.15)
        left, right = max(0.0, x_min - margin_x), min(
            float(resolution), x_max + margin_x
        )
        top, bottom = max(0.0, y_min - margin_y), min(
            float(resolution), y_max + margin_y
        )
        local_matches = []
        for match in matches:
            source_x, source_y = source_points[match.queryIdx].pt
            generated_x, generated_y = generated_points[match.trainIdx].pt
            if (
                left <= source_x <= right
                and top <= source_y <= bottom
                and left <= generated_x <= right
                and top <= generated_y <= bottom
            ):
                local_matches.append(match)
        if len(local_matches) < minimum_matches:
            per_box.append(
                {
                    "box_index": box_index,
                    "status": "manual_review",
                    "match_count": len(local_matches),
                    "reason": "Insufficient local animal-region feature matches.",
                }
            )
            result["status"] = "manual_review"
            result["reason"] = (
                "Per-animal geometry could not be verified for every source box."
            )
            result["per_box"] = per_box
            return result
        local_source = np.float32(
            [source_points[match.queryIdx].pt for match in local_matches]
        )
        local_generated = np.float32(
            [generated_points[match.trainIdx].pt for match in local_matches]
        )
        try:
            local_transform, local_inliers = cv2.estimateAffinePartial2D(
                local_source,
                local_generated,
                method=cv2.RANSAC,
                ransacReprojThreshold=max(1.0, resolution * tolerance_fraction / 2),
                maxIters=2000,
                confidence=0.99,
            )
        except cv2.error as error:
            result["status"] = "manual_review"
            result["reason"] = (
                f"OpenCV local affine estimation failed for box {box_index}: {error}"
            )
            return result
        local_inlier_count = (
            int(local_inliers.sum()) if local_inliers is not None else 0
        )
        if local_transform is None or local_inlier_count < minimum_matches:
            per_box.append(
                {
                    "box_index": box_index,
                    "status": "manual_review",
                    "match_count": len(local_matches),
                    "inlier_count": local_inlier_count,
                    "reason": "Local animal-region affine estimate is unstable.",
                }
            )
            result["status"] = "manual_review"
            result["reason"] = (
                "Per-animal geometry could not be verified for every source box."
            )
            result["per_box"] = per_box
            return result
        local_scale = math.hypot(
            float(local_transform[0, 0]), float(local_transform[1, 0])
        )
        local_rotation = math.degrees(
            math.atan2(
                float(local_transform[1, 0]), float(local_transform[0, 0])
            )
        )
        local_translation = math.hypot(
            float(local_transform[0, 2]), float(local_transform[1, 2])
        )
        locally_preserved = (
            local_inlier_count / len(local_matches) >= 0.35
            and abs(local_scale - 1.0) <= tolerance_fraction
            and abs(local_rotation) <= max(1.0, tolerance_fraction * 50)
            and local_translation <= max_shift
        )
        per_box.append(
            {
                "box_index": box_index,
                "status": "geometry_preserved" if locally_preserved else "geometry_changed",
                "match_count": len(local_matches),
                "inlier_count": local_inlier_count,
                "scale": local_scale,
                "rotation_degrees": local_rotation,
                "translation_pixels": local_translation,
            }
        )
        if not locally_preserved:
            result["status"] = "geometry_changed"
            result["reason"] = (
                f"Feature alignment changed within source animal box {box_index}."
            )
            result["per_box"] = per_box
            return result
    result["per_box"] = per_box
    return result


def _box_from_manual_labels(
    label_path: Path,
    class_names: list[str],
    width: int,
    height: int,
) -> tuple[list[ObjectAnnotation], list[str]]:
    try:
        text = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        return [], [str(error)]
    return parse_yolo_text(text, class_names, width, height)


def _synthetic_annotations(
    synthetic_root: Path,
    source_records: list[dict[str, Any]],
    annotations: dict[str, ImageAnnotations],
    split_by_path: dict[str, str],
    *,
    class_mapping: dict[str, str],
    manual_labels_dir: Path | None,
    minimum_matches: int,
    tolerance_fraction: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sources_by_path: dict[str, dict[str, Any]] = {}
    sources_by_checksum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sources_by_source_id: dict[str, dict[str, Any]] = {}
    root = Path(next(iter(source_records))["dataset_root"]) if source_records else None
    for record in source_records:
        source_path = (root / record["image_path"]).resolve() if root else None
        if source_path is not None:
            sources_by_path[str(source_path).casefold()] = record
        if record.get("checksum"):
            sources_by_checksum[str(record["checksum"]).lower()].append(record)
        if record.get("source_image_id"):
            sources_by_source_id[str(record["source_image_id"])] = record

    candidates: list[dict[str, Any]] = []
    reviews: list[dict[str, Any]] = []
    metadata_dir = synthetic_root / "metadata"
    if not metadata_dir.is_dir():
        return candidates, [
            {
                "type": "synthetic_metadata_missing",
                "message": f"No metadata directory found under {synthetic_root}.",
            }
        ]

    for metadata_path in sorted(metadata_dir.glob("*.json")):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError) as error:
            reviews.append(
                {
                    "type": "invalid_synthetic_metadata",
                    "metadata_path": str(metadata_path),
                    "message": str(error),
                }
            )
            continue
        if not isinstance(metadata, dict):
            reviews.append(
                {
                    "type": "invalid_synthetic_metadata",
                    "metadata_path": str(metadata_path),
                    "message": "Sidecar must contain a JSON object.",
                }
            )
            continue
        image_path_value = metadata.get("generated_image_path")
        generated_path = (
            Path(str(image_path_value)).expanduser().resolve()
            if image_path_value
            else (synthetic_root / "images" / f"{metadata_path.stem}.jpg").resolve()
        )
        try:
            generated_path.relative_to(synthetic_root.resolve())
        except ValueError:
            reviews.append(
                {
                    "type": "synthetic_path_escape",
                    "metadata_path": str(metadata_path),
                    "message": "Generated image path escapes the synthetic input root.",
                }
            )
            continue
        if not generated_path.is_file():
            reviews.append(
                {
                    "type": "missing_synthetic_image",
                    "metadata_path": str(metadata_path),
                    "generated_image_path": str(generated_path),
                }
            )
            continue

        source_record = None
        source_path_value = metadata.get("source_image_path")
        if source_path_value:
            source_record = sources_by_path.get(
                str(Path(str(source_path_value)).expanduser().resolve()).casefold()
            )
        if source_record is None and metadata.get("source_sha256"):
            matching = sources_by_checksum.get(str(metadata["source_sha256"]).lower(), [])
            source_record = matching[0] if len(matching) == 1 else None
        if source_record is None and metadata.get("source_image_id"):
            source_record = sources_by_source_id.get(str(metadata["source_image_id"]))
        if source_record is None:
            reviews.append(
                {
                    "type": "unmatched_synthetic_source",
                    "generated_image_path": str(generated_path),
                    "source_image_path": source_path_value,
                    "message": "Cannot unambiguously match generated image to an annotated real source.",
                }
            )
            continue
        source_split = split_by_path.get(source_record["image_path"])
        if source_split != "train":
            reviews.append(
                {
                    "type": "synthetic_test_leakage",
                    "generated_image_path": str(generated_path),
                    "source_image_path": source_record["image_path"],
                    "source_split": source_split,
                    "message": "Synthetic descendants of validation/test images are excluded.",
                }
            )
            continue
        source_annotation = annotations.get(source_record["image_path"])
        manual_path = (
            manual_labels_dir / f"{generated_path.stem}.txt"
            if manual_labels_dir is not None
            else None
        )
        has_manual_labels = manual_path is not None and manual_path.is_file()
        if (
            not has_manual_labels
            and (
                source_annotation is None
                or not source_annotation.boxes
                or source_annotation.errors
            )
        ):
            reviews.append(
                {
                    "type": "synthetic_source_unannotated",
                    "generated_image_path": str(generated_path),
                    "source_image_path": source_record["image_path"],
                    "message": "Source has no valid object boxes to preserve.",
                }
            )
            continue
        if metadata.get("quality_classification") == "Rejected":
            reviews.append(
                {
                    "type": "synthetic_quality_rejected",
                    "generated_image_path": str(generated_path),
                    "message": "A rejected synthetic image cannot be added to the detector dataset.",
                }
            )
            continue
        if not has_manual_labels:
            metadata_species = metadata.get("species")
            if isinstance(metadata_species, str):
                claimed_species = [metadata_species]
            elif isinstance(metadata_species, (list, tuple)):
                claimed_species = [str(value) for value in metadata_species]
            else:
                claimed_species = []
            claimed = {
                _mapped_name(value, class_mapping).casefold()
                for value in claimed_species
                if str(value).strip()
            }
            source_species = {
                _mapped_name(box.class_name, class_mapping).casefold()
                for box in source_annotation.boxes
            }
            if not claimed or not source_species.intersection(claimed):
                reviews.append(
                    {
                        "type": "synthetic_species_annotation_mismatch",
                        "generated_image_path": str(generated_path),
                        "source_image_path": source_record["image_path"],
                        "source_species": sorted(source_species),
                        "synthetic_species": sorted(claimed),
                        "message": "Automatic box transfer requires synthetic species metadata consistent with source boxes.",
                    }
                )
                continue
        settings = metadata.get("generation_settings")
        if not isinstance(settings, dict):
            settings = {}
        resolution = settings.get("resolution")
        resize_mode = settings.get("resize_mode")
        if (
            not isinstance(resolution, int)
            or isinstance(resolution, bool)
            or resolution <= 0
            or resize_mode not in {"letterbox", "center_crop", "stretch"}
        ):
            geometry = {
                "status": "manual_corrected" if has_manual_labels else "manual_review",
                "reason": (
                    "Manual boxes were supplied."
                    if has_manual_labels
                    else "Generation metadata lacks supported resolution/resize settings."
                ),
            }
        elif has_manual_labels:
            geometry = {
                "status": "manual_corrected",
                "reason": "Human-authored YOLO labels override automatic box transfer.",
            }
        else:
            geometry = validate_synthetic_geometry(
                root / source_record["image_path"],
                generated_path,
                resolution=resolution,
                resize_mode=resize_mode,
                source_boxes=[
                    box.bbox_xyxy for box in source_annotation.boxes
                ],
                source_width=source_annotation.width,
                source_height=source_annotation.height,
                minimum_matches=minimum_matches,
                tolerance_fraction=tolerance_fraction,
            )
        try:
            with Image.open(generated_path) as generated_image:
                width, height = ImageOps.exif_transpose(generated_image).size
        except (
            OSError,
            ValueError,
            SyntaxError,
            UnidentifiedImageError,
            Image.DecompressionBombError,
        ) as error:
            reviews.append(
                {
                    "type": "invalid_synthetic_image",
                    "generated_image_path": str(generated_path),
                    "message": str(error),
                }
            )
            continue

        if has_manual_labels:
            candidates.append(
                {
                    "source_kind": "synthetic",
                    "image_path": generated_path,
                    "metadata_path": metadata_path,
                    "metadata": metadata,
                    "source_record": source_record,
                    "boxes": None,
                    "manual_label_path": manual_path,
                    "geometry": geometry,
                    "annotation_path": source_record.get("annotation_path"),
                    "width": width,
                    "height": height,
                }
            )
            continue

        if metadata.get("quality_classification") != "Accepted":
            reviews.append(
                {
                    "type": "synthetic_quality_not_accepted",
                    "generated_image_path": str(generated_path),
                    "quality_classification": metadata.get("quality_classification"),
                    "message": "Synthetic samples require an Accepted quality result or manual YOLO review.",
                }
            )
            continue
        if geometry["status"] != "geometry_preserved":
            reviews.append(
                {
                    "type": "synthetic_geometry_review",
                    "generated_image_path": str(generated_path),
                    "source_image_path": source_record["image_path"],
                    "geometry": geometry,
                    "message": "Automatic box transfer is disabled unless geometry is consistent.",
                }
            )
            continue
        try:
            transferred = [
                ObjectAnnotation(
                    class_name=box.class_name,
                    bbox_xyxy=transform_box_to_square(
                        box.bbox_xyxy,
                        source_annotation.width,
                        source_annotation.height,
                        resolution,
                        resize_mode,
                    ),
                    source_class_id=box.source_class_id,
                )
                for box in source_annotation.boxes
            ]
        except ValueError as error:
            reviews.append(
                {
                    "type": "synthetic_box_transfer_invalid",
                    "generated_image_path": str(generated_path),
                    "message": str(error),
                }
            )
            continue
        candidates.append(
            {
                "source_kind": "synthetic",
                "image_path": generated_path,
                "metadata_path": metadata_path,
                "metadata": metadata,
                "source_record": source_record,
                "boxes": transferred,
                "manual_label_path": None,
                "geometry": geometry,
                "annotation_path": source_record.get("annotation_path"),
                "width": width,
                "height": height,
            }
        )
    return candidates, reviews


def _write_class_distribution(
    rows: list[dict[str, Any]],
    output_path: Path,
    class_names: list[str],
) -> None:
    counts: Counter[tuple[str, str]] = Counter()
    images: dict[tuple[str, str], set[str]] = defaultdict(set)
    class_to_id = {name: index for index, name in enumerate(class_names)}
    for row in rows:
        split = row["split"]
        image_key = row["image_path"]
        for box in row["boxes"]:
            key = (split, box.class_name)
            counts[key] += 1
            images[key].add(image_key)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("split", "class_id", "class_name", "instances", "images"),
        )
        writer.writeheader()
        for split in ("train", "validation", "test"):
            for name in class_names:
                writer.writerow(
                    {
                        "split": split,
                        "class_id": class_to_id[name],
                        "class_name": name,
                        "instances": counts[(split, name)],
                        "images": len(images[(split, name)]),
                    }
                )


def _write_data_yaml(output_root: Path, class_names: list[str]) -> Path:
    document = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": class_names,
    }
    path = output_root / "data.yaml"
    path.write_text(
        yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _select_visualization_rows(
    rows: list[dict[str, Any]],
    class_names: list[str],
    limit: int,
) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    ordered_rows = sorted(
        rows,
        key=lambda row: (
            row["split"],
            row["source_kind"],
            str(row["image_path"]),
        ),
    )
    buckets: dict[str, list[int]] = {name: [] for name in class_names}
    for index, row in enumerate(ordered_rows):
        for name in {
            box.class_name for box in row["boxes"]
        }:
            if name in buckets:
                buckets[name].append(index)

    selected: list[dict[str, Any]] = []
    selected_indices: set[int] = set()
    cursors = {name: 0 for name in class_names}
    while len(selected) < limit:
        added = False
        for name in class_names:
            candidates = buckets[name]
            while cursors[name] < len(candidates):
                index = candidates[cursors[name]]
                cursors[name] += 1
                if index in selected_indices:
                    continue
                selected_indices.add(index)
                selected.append(ordered_rows[index])
                added = True
                break
            if len(selected) >= limit:
                break
        if not added:
            break
    return selected


def prepare_detection_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    synthetic_dir: str | Path | None = None,
    class_mapping_path: str | Path | None = None,
    manual_synthetic_labels_dir: str | Path | None = None,
    split_fractions: dict[str, float] | None = None,
    seed: int = 42,
    group_fields: tuple[str, ...] = DEFAULT_GROUP_FIELDS,
    preview_limit: int = 24,
    geometry_minimum_matches: int = 8,
    geometry_tolerance_fraction: float = 0.02,
) -> dict[str, Any]:
    """Build YOLO images/labels and reports without modifying input images."""
    input_root = Path(input_dir).expanduser().resolve()
    output_root = Path(output_dir).expanduser().resolve()
    synthetic_root = (
        Path(synthetic_dir).expanduser().resolve() if synthetic_dir else None
    )
    manual_labels_root = (
        Path(manual_synthetic_labels_dir).expanduser().resolve()
        if manual_synthetic_labels_dir
        else None
    )
    if not input_root.is_dir():
        raise FileNotFoundError(f"Dataset input directory does not exist: {input_root}")
    if preview_limit < 0:
        raise ValueError("preview_limit must be non-negative.")
    for source_root in (input_root, synthetic_root):
        if source_root is None:
            continue
        try:
            output_root.relative_to(source_root)
        except ValueError:
            continue
        raise ValueError(
            f"Output directory must not be inside an input dataset: {source_root}"
        )
    if output_root.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_root}. Choose a new path "
            "to avoid overwriting existing files."
        )

    inspection = inspect_dataset(input_root, checksum=True)
    structure: DatasetStructure = inspection["structure"]
    if structure.dataset_format == "unknown":
        raise ValueError(
            "No supported dataset format was identified. Inspect the input structure "
            "or provide a recognizable COCO/YOLO/classification dataset."
        )
    parsed_annotations, parse_issues, _source_classes = _parse_real_annotations(
        input_root, structure, inspection
    )
    class_mapping = _load_class_mapping(class_mapping_path)
    all_records = [row for row in inspection["records"] if row.get("is_valid")]
    if not all_records:
        raise ValueError("No valid supported images were found in the input dataset.")
    for row in all_records:
        image_source = (input_root / row["image_path"]).resolve()
        try:
            image_source.relative_to(input_root)
        except ValueError:
            raise ValueError(
                f"Image path escapes dataset root through a symlink: {row['image_path']}"
            )
        row["dataset_root"] = str(input_root)
        annotation = parsed_annotations.get(row["image_path"])
        row["source_image_id"] = (
            hashlib.sha256(
                f"{row['image_path']}\0{row.get('checksum') or ''}".encode("utf-8")
            ).hexdigest()[:24]
        )
        if annotation is not None:
            annotation.dataset_split = (
                row.get("dataset_split") or annotation.dataset_split
            )

    split_by_path = _assign_real_splits(
        all_records,
        split_fractions or {"train": 0.8, "validation": 0.1, "test": 0.1},
        seed,
        group_fields,
    )
    validation: dict[str, Any] = {
        "input_root": str(input_root),
        "dataset_format": structure.dataset_format,
        "split_seed": seed,
        "split_fractions": split_fractions
        or {"train": 0.8, "validation": 0.1, "test": 0.1},
        "group_fields": list(group_fields),
        "split_policy": (
            "preserved_explicit_splits_with_group_leakage_check"
            if any(row.get("dataset_split") not in (None, "") for row in all_records)
            else "reproducible_group_aware_split"
        ),
        "errors": [],
        "warnings": [],
        "missing_annotation_count": 0,
        "invalid_annotation_count": 0,
        "invalid_box_count": 0,
        "classification_only_count": 0,
        "included_real_count": 0,
        "included_synthetic_count": 0,
        "excluded_synthetic_count": 0,
        "synthetic_reviews": [],
        "class_mapping": class_mapping,
    }
    validation["errors"].extend(
        {"type": "metadata_parse_error", "message": message}
        for message in inspection["metadata"].get("errors", [])
    )
    missing_references = set(
        inspection["metadata"].get("missing_image_references", [])
    )
    missing_references.update(inspection.get("missing_metadata_images", []))
    missing_reference_prefix = "COCO image reference does not exist: "
    for issue in parse_issues:
        issue_message = (
            str(issue.get("message", ""))
            if isinstance(issue, dict)
            else str(issue)
        )
        if issue_message.startswith(missing_reference_prefix):
            missing_references.add(
                issue_message[len(missing_reference_prefix) :]
            )
        else:
            validation["errors"].append(
                issue
                if isinstance(issue, dict)
                else {"type": "coco_reference_error", "message": issue_message}
            )
    validation["missing_image_reference_count"] = len(missing_references)
    validation["warnings"].extend(
        {
            "type": "missing_image_reference",
            "image_path": image_path,
            "message": "Dataset metadata references an image that was not found.",
        }
        for image_path in sorted(missing_references)
    )
    validation["errors"].extend(
        {"type": "invalid_image", "image_path": row["image_path"]}
        for row in inspection["records"]
        if not row.get("is_valid")
    )

    prepared: list[dict[str, Any]] = []
    for row in all_records:
        annotation = parsed_annotations.get(row["image_path"])
        if annotation is None:
            annotation = ImageAnnotations(
                image_path=row["image_path"],
                width=int(row.get("image_width") or 0),
                height=int(row.get("image_height") or 0),
                image_labels=_record_label_metadata(row),
            )
        if annotation.errors:
            validation["invalid_annotation_count"] += 1
            validation["invalid_box_count"] += sum(
                "bounding box" in error.casefold()
                for error in annotation.errors
            )
            validation["errors"].append(
                {
                    "type": "invalid_annotation",
                    "image_path": row["image_path"],
                    "errors": annotation.errors,
                }
            )
            continue
        if not annotation.boxes:
            if (
                structure.dataset_format == "coco_detection"
                and annotation.annotation_format == "coco"
                and not annotation.image_labels
            ):
                prepared.append(
                    {
                        "source_kind": "real",
                        "image_path": input_root / row["image_path"],
                        "source_record": row,
                        "annotation_path": row.get("annotation_path"),
                        "source_annotation_format": annotation.annotation_format,
                        "split": split_by_path[row["image_path"]],
                        "boxes": [],
                        "width": annotation.width,
                        "height": annotation.height,
                        "geometry": None,
                        "metadata_path": None,
                        "generated_image_id": None,
                        "source_image_id": row["source_image_id"],
                        "species": [],
                        "manual_label_path": None,
                    }
                )
            elif annotation.image_labels:
                validation["classification_only_count"] += 1
                validation["warnings"].append(
                    {
                        "type": "image_level_label_not_box",
                        "image_path": row["image_path"],
                        "image_labels": annotation.image_labels,
                        "message": "Image-level species labels are not converted into bounding boxes.",
                    }
                )
            else:
                validation["missing_annotation_count"] += 1
                validation["warnings"].append(
                    {
                        "type": "missing_annotation",
                        "image_path": row["image_path"],
                        "message": "No object bounding boxes are available; image was not used as a detector sample.",
                    }
                )
            continue
        mapped_boxes = [
            ObjectAnnotation(
                class_name=_mapped_name(box.class_name, class_mapping),
                bbox_xyxy=box.bbox_xyxy,
                source_class_id=box.source_class_id,
            )
            for box in annotation.boxes
        ]
        prepared.append(
            {
                "source_kind": "real",
                "image_path": input_root / row["image_path"],
                "source_record": row,
                "annotation_path": row.get("annotation_path"),
                "source_annotation_format": annotation.annotation_format,
                "split": split_by_path[row["image_path"]],
                "boxes": mapped_boxes,
                "width": annotation.width,
                "height": annotation.height,
                "geometry": None,
                "metadata_path": None,
                "generated_image_id": None,
                "source_image_id": row["source_image_id"],
                "species": annotation.image_labels
                or sorted(
                    {box.class_name for box in mapped_boxes},
                    key=str.casefold,
                ),
                "manual_label_path": None,
            }
        )

    observed_real_names = {
        box.class_name for row in prepared for box in row["boxes"]
    }
    real_class_names: list[str] = []
    seen_real_names: set[str] = set()
    for name in [
        *(_mapped_name(name, class_mapping) for name in _source_classes),
        *sorted(observed_real_names, key=lambda value: (value.casefold(), value)),
    ]:
        normalized = name.casefold()
        if normalized not in seen_real_names:
            seen_real_names.add(normalized)
            real_class_names.append(name)
    real_display_names = {
        name.casefold(): name for name in real_class_names
    }
    for row in prepared:
        row["boxes"] = [
            ObjectAnnotation(
                class_name=real_display_names[box.class_name.casefold()],
                bbox_xyxy=box.bbox_xyxy,
                source_class_id=box.source_class_id,
            )
            for box in row["boxes"]
        ]

    synthetic_reviews: list[dict[str, Any]] = []
    if synthetic_root is not None:
        synthetic_candidates, synthetic_reviews = _synthetic_annotations(
            synthetic_root,
            all_records,
            parsed_annotations,
            split_by_path,
            class_mapping=class_mapping,
            manual_labels_dir=manual_labels_root,
            minimum_matches=geometry_minimum_matches,
            tolerance_fraction=geometry_tolerance_fraction,
        )
        for candidate in synthetic_candidates:
            boxes = candidate["boxes"]
            if candidate["manual_label_path"] is not None:
                boxes, errors = _box_from_manual_labels(
                    candidate["manual_label_path"],
                    real_class_names,
                    candidate["width"],
                    candidate["height"],
                )
                if errors:
                    synthetic_reviews.append(
                        {
                            "type": "invalid_manual_synthetic_annotation",
                            "generated_image_path": str(candidate["image_path"]),
                            "annotation_path": str(candidate["manual_label_path"]),
                            "errors": errors,
                        }
                    )
                    continue
                if not boxes:
                    synthetic_reviews.append(
                        {
                            "type": "empty_manual_synthetic_annotation",
                            "generated_image_path": str(candidate["image_path"]),
                            "message": "An empty manual label file cannot verify a source animal annotation.",
                        }
                    )
                    continue
                boxes = [
                    ObjectAnnotation(
                        class_name=_mapped_name(box.class_name, class_mapping),
                        bbox_xyxy=box.bbox_xyxy,
                        source_class_id=box.source_class_id,
                    )
                    for box in boxes
                ]
                candidate["manual_reviewed"] = True
            else:
                boxes = [
                    ObjectAnnotation(
                        class_name=_mapped_name(box.class_name, class_mapping),
                        bbox_xyxy=box.bbox_xyxy,
                        source_class_id=box.source_class_id,
                    )
                    for box in boxes
                ]
            candidate["boxes"] = boxes
            candidate["split"] = "train"
            candidate["source_annotation_format"] = (
                "manual_yolo" if candidate.get("manual_reviewed") else "transferred"
            )
            candidate["source_image_id"] = candidate["metadata"].get(
                "source_image_id"
            )
            candidate["generated_image_id"] = candidate["metadata"].get(
                "generated_image_id"
            )
            candidate["species"] = candidate["metadata"].get("species")
            candidate["manual_reviewed"] = bool(candidate.get("manual_reviewed"))
            prepared.append(candidate)

    observed_class_names = {
        box.class_name for row in prepared for box in row["boxes"]
    }
    class_names = list(real_class_names)
    seen_class_names = {name.casefold() for name in class_names}
    for name in sorted(
        observed_class_names,
        key=lambda value: (value.casefold(), value),
    ):
        if name.casefold() not in seen_class_names:
            class_names.append(name)
            seen_class_names.add(name.casefold())
    class_display_names = {name.casefold(): name for name in class_names}
    for row in prepared:
        row["boxes"] = [
            ObjectAnnotation(
                class_name=class_display_names[box.class_name.casefold()],
                bbox_xyxy=box.bbox_xyxy,
                source_class_id=box.source_class_id,
            )
            for box in row["boxes"]
        ]
    class_to_id = {name: index for index, name in enumerate(class_names)}
    validation["synthetic_reviews"] = synthetic_reviews
    validation["excluded_synthetic_count"] = len(synthetic_reviews)
    validation["included_real_count"] = sum(
        row["source_kind"] == "real" for row in prepared
    )
    validation["included_synthetic_count"] = sum(
        row["source_kind"] == "synthetic" for row in prepared
    )
    validation["class_names"] = class_names
    validation["class_count"] = len(class_names)
    if not class_names:
        validation["warnings"].append(
            {
                "type": "no_object_classes",
                "message": (
                    "No valid bounding boxes were found. Image-level labels were not "
                    "converted, so data.yaml contains no detection classes."
                ),
            }
        )
    validation["geometry_validation_note"] = (
        "ORB/RANSAC is a conservative global image-alignment screen, not proof of "
        "per-animal geometry preservation. Samples without a stable identity-like "
        "transform require manual YOLO labels."
    )

    output_root.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "validation", "test"):
        folder = "val" if split_name == "validation" else split_name
        (output_root / "images" / folder).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / folder).mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    class_counter: Counter[str] = Counter()
    annotation_counts: Counter[str] = Counter()
    empty_label_counts: Counter[str] = Counter()
    labels_created: Counter[str] = Counter()
    serialized_label_errors: list[dict[str, Any]] = []
    output_image_names: set[tuple[str, str]] = set()
    for row in sorted(
        prepared,
        key=lambda item: (
            item["split"],
            item["source_kind"],
            str(item["image_path"]),
        ),
    ):
        image_path = Path(row["image_path"]).resolve()
        identity = (
            row.get("generated_image_id")
            or row.get("source_image_id")
            or str(image_path)
        )
        output_stem = hashlib.sha256(
            f"{row['source_kind']}\0{identity}\0{image_path.name}".encode("utf-8")
        ).hexdigest()[:12] + "_" + image_path.stem
        output_suffix = image_path.suffix.lower()
        split_folder = "val" if row["split"] == "validation" else row["split"]
        output_image = output_root / "images" / split_folder / f"{output_stem}{output_suffix}"
        output_label = output_root / "labels" / split_folder / f"{output_stem}.txt"
        image_identity = (split_folder, output_image.name.casefold())
        if image_identity in output_image_names:
            raise ValueError(f"Duplicate output image filename: {output_image.name}")
        output_image_names.add(image_identity)
        if output_label.exists():
            raise ValueError(f"Duplicate output label filename: {output_label.name}")
        shutil.copy2(image_path, output_image)
        label_text = write_yolo_label(
            row["boxes"], class_to_id, row["width"], row["height"]
        )
        _, label_errors = parse_yolo_text(
            label_text,
            class_names,
            row["width"],
            row["height"],
        )
        if label_errors:
            serialized_label_errors.append(
                {
                    "type": "invalid_serialized_yolo_label",
                    "image_path": str(row["image_path"]),
                    "errors": label_errors,
                }
            )
        output_label.write_text(label_text, encoding="utf-8")
        annotation_counts[row["split"]] += len(row["boxes"])
        labels_created[row["split"]] += 1
        if not row["boxes"]:
            empty_label_counts[row["split"]] += 1
        for box in row["boxes"]:
            class_counter[box.class_name] += 1
        relative_image = output_image.relative_to(output_root).as_posix()
        relative_label = output_label.relative_to(output_root).as_posix()
        source_record = row.get("source_record", {})
        metadata = row.get("metadata", {})
        manifest_rows.append(
            {
                "image_path": relative_image,
                "label_path": relative_label,
                "split": row["split"],
                "source_kind": row["source_kind"],
                "source_image_path": str(
                    source_record.get("image_path")
                    or metadata.get("source_image_path")
                    or ""
                ),
                "source_dataset": source_record.get("source_dataset") or "",
                "domain": source_record.get("domain")
                or metadata.get("domain")
                or "unknown",
                "source_split": _normalize_split(
                    source_record.get("dataset_split")
                )
                or "",
                "capture_sequence": source_record.get("capture_sequence") or "",
                "camera_id": source_record.get("camera_id") or "",
                "location_id": source_record.get("location_id") or "",
                "group_id": source_record.get("group_id") or "",
                "checksum": source_record.get("checksum") or "",
                "source_image_id": row.get("source_image_id") or "",
                "generated_image_id": row.get("generated_image_id") or "",
                "source_annotation_format": row.get("source_annotation_format") or "",
                "source_annotation_path": row.get("annotation_path") or "",
                "manual_annotation_path": str(row.get("manual_label_path") or ""),
                "generation_metadata_path": str(row.get("metadata_path") or ""),
                "species": json.dumps(row.get("species") or [], ensure_ascii=False),
                "box_count": len(row["boxes"]),
                "geometry_status": (
                    row.get("geometry", {}).get("status", "not_applicable")
                    if row.get("geometry")
                    else "not_applicable"
                ),
                "manual_reviewed": bool(row.get("manual_reviewed", False)),
            }
        )

    _write_class_distribution(
        [
            {
                "split": row["split"],
                "image_path": str(row["image_path"]),
                "boxes": row["boxes"],
            }
            for row in prepared
        ],
        output_root / "class_distribution.csv",
        class_names,
    )
    reports_dir = output_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        output_root / "class_distribution.csv",
        reports_dir / "class_distribution.csv",
    )
    manifest_path = output_root / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as file:
        fields = (
            "image_path",
            "label_path",
            "split",
            "source_kind",
            "source_image_path",
            "source_dataset",
            "domain",
            "source_split",
            "capture_sequence",
            "camera_id",
            "location_id",
            "group_id",
            "checksum",
            "source_image_id",
            "generated_image_id",
            "source_annotation_format",
            "source_annotation_path",
            "manual_annotation_path",
            "generation_metadata_path",
            "species",
            "box_count",
            "geometry_status",
            "manual_reviewed",
        )
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)
    visual_dir = output_root / "visualizations" / "annotations"
    previews = _select_visualization_rows(prepared, class_names, preview_limit)
    preview_categories: set[str] = set()
    for row in previews:
        image_path = Path(row["image_path"]).resolve()
        identity = (
            row.get("generated_image_id")
            or row.get("source_image_id")
            or str(image_path)
        )
        name = hashlib.sha256(
            f"{row['source_kind']}\0{identity}\0{image_path.name}".encode("utf-8")
        ).hexdigest()[:12] + "_" + image_path.stem
        output_image = (
            output_root
            / "images"
            / ("val" if row["split"] == "validation" else row["split"])
            / f"{name}{image_path.suffix.lower()}"
        )
        preview_categories.update(box.class_name for box in row["boxes"])
        visualize_annotations(
            output_image,
            row["boxes"],
            class_to_id,
            visual_dir / f"{name}.jpg",
        )
    _write_data_yaml(output_root, class_names)
    checksum_splits: dict[str, set[str]] = defaultdict(set)
    for row in all_records:
        checksum = row.get("checksum")
        if checksum:
            checksum_splits[str(checksum)].add(split_by_path[row["image_path"]])
    cross_split_duplicate_hashes = sum(
        len(splits) > 1 for splits in checksum_splits.values()
    )
    if cross_split_duplicate_hashes:
        validation["errors"].append(
            {
                "type": "duplicate_image_hash_across_splits",
                "count": cross_split_duplicate_hashes,
            }
        )
    missing_label_count = sum(
        not (output_root / row["label_path"]).is_file()
        for row in manifest_rows
    )
    output_image_stems = {
        (split_folder, image_path.stem.casefold())
        for split_folder in ("train", "val", "test")
        for image_path in (output_root / "images" / split_folder).iterdir()
        if image_path.is_file()
    }
    unmatched_label_count = sum(
        (split_folder, label_path.stem.casefold()) not in output_image_stems
        for split_folder in ("train", "val", "test")
        for label_path in (output_root / "labels" / split_folder).glob("*.txt")
    )
    data_yaml_path = output_root / "data.yaml"
    data_yaml_document = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    data_yaml_valid = (
        isinstance(data_yaml_document, dict)
        and data_yaml_document.get("train") == "images/train"
        and data_yaml_document.get("val") == "images/val"
        and data_yaml_document.get("test") == "images/test"
        and data_yaml_document.get("names") == class_names
    )
    output_inspection = inspect_dataset(output_root, checksum=False)
    output_inspection["records"] = [
        row
        for row in output_inspection["records"]
        if str(row["image_path"]).replace("\\", "/").startswith("images/")
    ]
    output_image_paths = {
        row["image_path"] for row in output_inspection["records"]
    }
    output_inspection["duplicates"] = [
        duplicate
        for duplicate in output_inspection["duplicates"]
        if all(
            image_path in output_image_paths
            for image_path in duplicate["image_paths"]
        )
    ]
    output_dataset_validation = validate_dataset(output_inspection)
    if not output_dataset_validation["valid"]:
        validation["errors"].append(
            {
                "type": "prepared_dataset_validation_failed",
                "error_count": output_dataset_validation["error_count"],
            }
        )
    validation["errors"].extend(serialized_label_errors)
    if not data_yaml_valid:
        validation["errors"].append(
            {"type": "invalid_data_yaml", "path": str(data_yaml_path)}
        )
    validation.update(
        {
            "real_images_by_split": {
                split: sum(
                    row["source_kind"] == "real" and row["split"] == split
                    for row in prepared
                )
                for split in ("train", "validation", "test")
            },
            "synthetic_images_by_split": {
                split: sum(
                    row["source_kind"] == "synthetic" and row["split"] == split
                    for row in prepared
                )
                for split in ("train", "validation", "test")
            },
            "object_instances_by_class": dict(sorted(class_counter.items())),
            "annotations_by_split": {
                split: annotation_counts[split]
                for split in ("train", "validation", "test")
            },
            "empty_labels_by_split": {
                split: empty_label_counts[split]
                for split in ("train", "validation", "test")
            },
            "labels_created_by_split": {
                split: labels_created[split]
                for split in ("train", "validation", "test")
            },
            "missing_label_count": missing_label_count,
            "unmatched_label_count": unmatched_label_count,
            "yolo_normalized_validation_error_count": sum(
                len(item["errors"]) for item in serialized_label_errors
            ),
            "output_dataset_validation": {
                "valid": output_dataset_validation["valid"],
                "image_count": output_dataset_validation["image_count"],
                "error_count": output_dataset_validation["error_count"],
                "warning_count": output_dataset_validation["warning_count"],
                "missing_annotation_count": output_dataset_validation[
                    "missing_annotation_count"
                ],
                "errors": output_dataset_validation["errors"],
                "warnings": output_dataset_validation["warnings"],
            },
            "duplicate_image_hashes_across_splits": cross_split_duplicate_hashes,
            "split_assignment_sha256": hashlib.sha256(
                "\n".join(
                    f"{path}\0{split_by_path[path]}"
                    for path in sorted(split_by_path)
                ).encode("utf-8")
            ).hexdigest(),
            "split_grouping_limitation": (
                "ENA24 has no reliable capture-sequence or camera grouping metadata. "
                "Only identical SHA-256 image contents are kept together; no group "
                "identifiers are inferred."
            ),
            "class_distribution_by_split": {
                split: {
                    name: sum(
                        box.class_name == name
                        for row in prepared
                        if row["split"] == split
                        for box in row["boxes"]
                    )
                    for name in class_names
                }
                for split in ("train", "validation", "test")
            },
            "visualization_count": len(previews),
            "visualization_categories": sorted(
                preview_categories,
                key=lambda value: (value.casefold(), value),
            ),
            "data_yaml_valid": data_yaml_valid,
            "output_root": str(output_root),
            "manifest": str(manifest_path),
            "data_yaml": str(data_yaml_path),
        }
    )
    validation["valid"] = not validation["errors"]
    report_path = output_root / "annotation_validation.json"
    report_text = json.dumps(
        validation, indent=2, ensure_ascii=False, sort_keys=True
    ) + "\n"
    report_path.write_text(report_text, encoding="utf-8")
    (reports_dir / "annotation_validation.json").write_text(
        report_text,
        encoding="utf-8",
    )
    (reports_dir / "dataset_validation.json").write_text(
        json.dumps(
            output_dataset_validation,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return validation
