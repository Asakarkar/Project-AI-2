"""Dataset integrity validation for images, annotations, and split metadata."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from src.data.adapters.base_adapter import DatasetStructure
from src.data.adapters.yolo_adapter import YoloAdapter

logger = logging.getLogger(__name__)
DETECTION_FORMATS = {"coco_detection", "yolo_detection"}


def _is_number(value: Any) -> bool:
    if isinstance(value, int) and not isinstance(value, bool):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _check_bbox(bbox: Any) -> bool:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False
    if not all(_is_number(value) for value in bbox):
        return False
    x, y, width, height = bbox
    return width > 0 and height > 0 and x >= 0 and y >= 0


def _yolo_class_count(root: Path, structure: DatasetStructure) -> int | None:
    for relative in structure.metadata_files:
        if Path(relative).name.lower() not in {"data.yaml", "dataset.yaml"}:
            continue
        try:
            with (root / relative).open("r", encoding="utf-8") as file:
                data = yaml.safe_load(file)
        except (OSError, yaml.YAMLError, UnicodeError) as error:
            logger.warning("Cannot parse YOLO class names from %s: %s", relative, error)
            continue
        names = data.get("names") if isinstance(data, dict) else None
        if isinstance(names, list):
            return len(names)
        if isinstance(names, dict):
            return len(names)
    return None


def validate_dataset(inspection: dict[str, Any]) -> dict[str, Any]:
    root = Path(inspection["root"])
    structure: DatasetStructure = inspection["structure"]
    records = inspection["records"]
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    record_by_path = {record["image_path"]: record for record in records}
    valid_paths = {path for path, record in record_by_path.items() if record["is_valid"]}

    for record in records:
        if not record["is_valid"]:
            errors.append(
                {
                    "type": "invalid_image",
                    "image_path": record["image_path"],
                    "message": "Image cannot be decoded or has an unsupported/corrupted payload.",
                }
            )
        annotation_path = record.get("annotation_path")
        if annotation_path:
            resolved_annotation = (root / annotation_path).resolve()
            try:
                resolved_annotation.relative_to(root.resolve())
            except ValueError:
                errors.append(
                    {
                        "type": "invalid_annotation_reference",
                        "image_path": record["image_path"],
                        "annotation_path": annotation_path,
                        "message": "Referenced annotation path escapes the dataset root.",
                    }
                )
            else:
                if not resolved_annotation.is_file():
                    errors.append(
                        {
                            "type": "invalid_annotation_reference",
                            "image_path": record["image_path"],
                            "annotation_path": annotation_path,
                            "message": "Referenced annotation file does not exist.",
                        }
                    )

    missing_references = set(
        inspection["metadata"].get("missing_image_references", [])
    )
    missing_references.update(inspection.get("missing_metadata_images", []))
    for image_path in sorted(path for path in missing_references if path):
        errors.append(
            {
                "type": "missing_image",
                "image_path": image_path,
                "message": "Metadata references an image that was not found.",
            }
        )

    if structure.dataset_format == "coco_detection":
        document = inspection["metadata"].get("coco_document")
        if document is None:
            errors.append(
                {
                    "type": "invalid_coco_metadata",
                    "message": "COCO metadata could not be parsed using the inspected schema.",
                }
            )
        else:
            images_by_id = {
                image.get("id"): image
                for image in document.get("images", [])
                if isinstance(image, dict)
            }
            category_ids = {
                category.get("id")
                for category in document.get("categories", [])
                if isinstance(category, dict)
            }
            seen_annotations: set[Any] = set()
            for annotation in document.get("annotations", []):
                image_id = annotation.get("image_id")
                image = images_by_id.get(image_id)
                if image is None:
                    errors.append(
                        {
                            "type": "invalid_annotation_reference",
                            "annotation_id": annotation.get("id"),
                            "message": f"Unknown COCO image_id {image_id!r}.",
                        }
                    )
                if annotation.get("category_id") not in category_ids:
                    errors.append(
                        {
                            "type": "invalid_class_id",
                            "annotation_id": annotation.get("id"),
                            "class_id": annotation.get("category_id"),
                        }
                    )
                bbox = annotation.get("bbox")
                if not _check_bbox(bbox):
                    errors.append(
                        {
                            "type": "invalid_bounding_box",
                            "annotation_id": annotation.get("id"),
                            "bbox": bbox,
                        }
                    )
                elif image is not None:
                    width, height = image.get("width"), image.get("height")
                    if (
                        _is_number(width)
                        and _is_number(height)
                        and (bbox[0] + bbox[2] > width or bbox[1] + bbox[3] > height)
                    ):
                        errors.append(
                            {
                                "type": "invalid_bounding_box",
                                "annotation_id": annotation.get("id"),
                                "bbox": bbox,
                                "message": "COCO bounding box exceeds image dimensions.",
                            }
                        )
                if image_id is not None:
                    seen_annotations.add(image_id)

            present_basenames = {Path(path).name.lower() for path in record_by_path}
            for image_id, image in images_by_id.items():
                filename = image.get("file_name")
                normalized = Path(filename).as_posix() if isinstance(filename, str) else ""
                if (
                    normalized not in record_by_path
                    and Path(normalized).name.lower() not in present_basenames
                ):
                    errors.append(
                        {
                            "type": "missing_image",
                            "image_path": filename,
                            "message": "COCO metadata references an image that was not found.",
                        }
                    )
                if image_id not in seen_annotations:
                    warnings.append(
                        {
                            "type": "missing_annotation",
                            "image_path": filename,
                            "message": "No COCO annotation references this image.",
                        }
                    )

    if structure.dataset_format == "yolo_detection":
        adapter = YoloAdapter(root, structure)
        class_count = _yolo_class_count(root, structure)
        for record in records:
            image_path = root / Path(record["image_path"])
            label_path = adapter.label_path(image_path)
            annotation_path = label_path.relative_to(root).as_posix()
            if not label_path.is_file():
                warnings.append(
                    {
                        "type": "missing_annotation",
                        "image_path": record["image_path"],
                        "message": f"YOLO label file not found: {annotation_path}",
                    }
                )
                continue
            try:
                lines = label_path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError) as error:
                errors.append(
                    {
                        "type": "invalid_annotation_file",
                        "annotation_path": annotation_path,
                        "message": str(error),
                    }
                )
                continue
            nonempty = [line.strip() for line in lines if line.strip()]
            if not nonempty:
                warnings.append(
                    {"type": "empty_label", "annotation_path": annotation_path}
                )
            for line_number, line in enumerate(nonempty, start=1):
                pieces = line.split()
                if len(pieces) != 5:
                    errors.append(
                        {
                            "type": "invalid_yolo_label",
                            "annotation_path": annotation_path,
                            "line": line_number,
                            "message": "Expected class_id x_center y_center width height.",
                        }
                    )
                    continue
                try:
                    class_id = int(pieces[0])
                    box = [float(value) for value in pieces[1:]]
                except ValueError:
                    errors.append(
                        {
                            "type": "invalid_yolo_label",
                            "annotation_path": annotation_path,
                            "line": line_number,
                            "message": "Class ID and box coordinates must be numeric.",
                        }
                    )
                    continue
                if class_id < 0 or (class_count is not None and class_id >= class_count):
                    errors.append(
                        {
                            "type": "invalid_class_id",
                            "annotation_path": annotation_path,
                            "line": line_number,
                            "class_id": class_id,
                        }
                    )
                center_x, center_y, width, height = box
                if (
                    not all(math.isfinite(value) for value in box)
                    or width <= 0
                    or height <= 0
                    or center_x < 0
                    or center_y < 0
                    or center_x > 1
                    or center_y > 1
                    or center_x - width / 2 < 0
                    or center_y - height / 2 < 0
                    or center_x + width / 2 > 1
                    or center_y + height / 2 > 1
                ):
                    errors.append(
                        {
                            "type": "invalid_bounding_box",
                            "annotation_path": annotation_path,
                            "line": line_number,
                            "box": box,
                        }
                    )

    duplicate_splits: dict[str, set[str]] = defaultdict(set)
    camera_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        split = record.get("dataset_split")
        if split:
            if record.get("checksum"):
                duplicate_splits[record["checksum"]].add(str(split))
            if record.get("camera_id"):
                camera_splits[str(record["camera_id"])].add(str(split))
    for group, splits in duplicate_splits.items():
        if len(splits) > 1:
            warnings.append(
                {
                    "type": "inconsistent_split",
                    "group": group,
                    "splits": sorted(splits),
                    "message": "Duplicate image content appears in multiple splits.",
                }
            )
    for camera_id, splits in camera_splits.items():
        if len(splits) > 1:
            warnings.append(
                {
                    "type": "inconsistent_split",
                    "group": camera_id,
                    "splits": sorted(splits),
                    "message": "Images from one camera_id appear in multiple splits.",
                }
            )

    errors.extend(
        {"type": "metadata_parse_error", "message": message}
        for message in inspection["metadata"].get("errors", [])
    )
    missing_annotation_count = (
        sum(item["type"] == "missing_annotation" for item in warnings)
        if structure.dataset_format in DETECTION_FORMATS
        else 0
    )
    return {
        "valid": not errors,
        "dataset_format": structure.dataset_format,
        "image_count": len(records),
        "valid_image_count": len(valid_paths),
        "corrupted_image_count": len(records) - len(valid_paths),
        "duplicate_image_count": sum(
            item["count"] - 1 for item in inspection["duplicates"]
        ),
        "missing_annotation_count": missing_annotation_count,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }
