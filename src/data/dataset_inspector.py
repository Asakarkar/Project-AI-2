"""Image-by-image inspection and canonical metadata normalization."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.data.adapters.base_adapter import DatasetStructure
from src.data.dataset_detector import IMAGE_SUFFIXES, detect_dataset
from src.data.duplicate_detector import find_duplicates
from src.data.image_metadata import inspect_image
from src.data.metadata_parser import CANONICAL_FIELDS, parse_dataset_metadata

DOMAIN_ALIASES = {
    "day": "day",
    "daytime": "day",
    "diurnal": "day",
    "night": "night",
    "nighttime": "night",
    "nocturnal": "night",
}


def _normalize_domain(value: Any) -> str:
    if value is None:
        return "unknown"
    return DOMAIN_ALIASES.get(str(value).strip().lower(), "unknown")


def _metadata_match(
    relative: str,
    metadata: dict[str, dict[str, Any]],
    basename_index: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    if relative in metadata:
        return metadata[relative]
    matches = basename_index.get(Path(relative).name.lower(), [])
    return matches[0] if len(matches) == 1 else {}


def inspect_dataset(
    input_dir: str | Path,
    *,
    source_dataset: str | None = None,
    checksum: bool = True,
    format_override: str | None = None,
) -> dict[str, Any]:
    """Inspect image files one at a time and normalize metadata in memory."""
    root = Path(input_dir).expanduser().resolve()
    structure: DatasetStructure = detect_dataset(root)
    if format_override is not None:
        formats = {
            "coco_detection": "coco",
            "yolo_detection": "yolo",
            "classification_species": None,
            "classification_domain": None,
            "custom_images": None,
        }
        if format_override not in formats:
            raise ValueError(f"Unsupported dataset format override: {format_override}")
        structure = replace(
            structure,
            dataset_format=format_override,
            confidence="user_configured",
            annotation_format=formats[format_override],
        )
    parsed = parse_dataset_metadata(root, structure)
    metadata: dict[str, dict[str, Any]] = parsed["metadata_by_image"]
    basename_index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, value in metadata.items():
        basename_index[Path(key).name.lower()].append(value)

    image_paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    records: list[dict[str, Any]] = []
    quality: list[dict[str, Any]] = []
    for path in image_paths:
        relative = path.relative_to(root).as_posix()
        found = _metadata_match(relative, metadata, basename_index)
        details = inspect_image(path, checksum=checksum)
        record: dict[str, Any] = {
            field: None for field in CANONICAL_FIELDS
        }
        record.update(
            {
                "image_path": relative,
                "image_filename": path.name,
                "species": found.get("species"),
                "domain": _normalize_domain(found.get("domain")),
                "image_width": details["image_width"],
                "image_height": details["image_height"],
                "file_size": details["file_size"],
                "annotation_path": found.get("annotation_path"),
                "annotation_format": found.get(
                    "annotation_format", structure.annotation_format
                ),
                "dataset_split": found.get("dataset_split"),
                "source_dataset": source_dataset or root.name,
                "checksum": details["checksum"],
                "capture_timestamp": found.get(
                    "capture_timestamp", details["capture_timestamp"]
                ),
                "camera_id": found.get("camera_id", details["camera_id"]),
                "capture_sequence": found.get("capture_sequence"),
                "location_id": found.get("location_id"),
                "group_id": found.get("group_id"),
                "is_valid": details["is_valid"],
            }
        )
        if structure.annotation_format == "yolo" and not record["annotation_path"]:
            from src.data.adapters.yolo_adapter import YoloAdapter

            yolo = YoloAdapter(root, structure)
            label_path = yolo.label_path(path)
            if label_path.exists():
                record["annotation_path"] = label_path.relative_to(root).as_posix()
                record["annotation_format"] = "yolo"
        records.append(record)
        if not details["is_valid"]:
            quality.append(
                {
                    "image_path": relative,
                    "status": "corrupted_or_unsupported",
                    "error": details["error"],
                    "file_size": details["file_size"],
                    "image_width": None,
                    "image_height": None,
                }
            )
        else:
            quality.append(
                {
                    "image_path": relative,
                    "status": "valid",
                    "error": "",
                    "file_size": details["file_size"],
                    "image_width": details["image_width"],
                    "image_height": details["image_height"],
                }
            )

    image_keys = {record["image_path"] for record in records}
    image_basenames: dict[str, int] = defaultdict(int)
    for record in records:
        image_basenames[Path(record["image_path"]).name.lower()] += 1
    missing_metadata_images = sorted(
        key
        for key in metadata
        if key not in image_keys
        and Path(key).name
        and image_basenames.get(Path(key).name.lower(), 0) != 1
    )
    duplicates = find_duplicates(records)
    return {
        "root": str(root),
        "structure": structure,
        "records": records,
        "quality": quality,
        "duplicates": duplicates,
        "metadata": parsed,
        "missing_metadata_images": missing_metadata_images,
    }
