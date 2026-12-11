"""Normalize recognized metadata into canonical per-image fields."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.data.adapters.base_adapter import DatasetStructure
from src.data.adapters.coco_camera_traps import CocoCameraTrapsAdapter
from src.data.adapters.coco_adapter import CocoAdapter, is_coco_document, read_coco_document
from src.data.adapters.csv_metadata import CsvMetadataAdapter
from src.data.adapters.folder_classification import FolderClassificationAdapter
from src.data.adapters.yolo_adapter import YoloAdapter

CANONICAL_FIELDS = [
    "image_path",
    "image_filename",
    "species",
    "domain",
    "image_width",
    "image_height",
    "file_size",
    "annotation_path",
    "annotation_format",
    "dataset_split",
    "source_dataset",
    "checksum",
    "capture_timestamp",
    "camera_id",
    "capture_sequence",
    "location_id",
    "group_id",
]


def _key(path: str) -> str:
    key = Path(path.replace("\\", "/")).as_posix()
    while key.startswith("./"):
        key = key[2:]
    return key


def _merge_records(
    target: dict[str, dict[str, Any]], source: dict[str, dict[str, Any]]
) -> None:
    for path, values in source.items():
        normalized = _key(path)
        target.setdefault(normalized, {}).update(
            {key: value for key, value in values.items() if value is not None}
        )


def _generic_json_records(
    path: Path,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    try:
        with path.open("r", encoding="utf-8") as file:
            document = json.load(file)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        return {}, [f"Could not parse JSON metadata {path.name}: {error}"]

    if is_coco_document(document):
        return {}, []
    rows = document if isinstance(document, list) else None
    if isinstance(document, dict):
        for key in ("records", "items", "images", "data"):
            if isinstance(document.get(key), list):
                rows = document[key]
                break
    if rows is None or not all(isinstance(row, dict) for row in rows):
        return {}, [
            f"JSON metadata {path.name} has no recognized record list; its schema was not assumed."
        ]

    result: dict[str, dict[str, Any]] = {}
    image_keys = ("image_path", "file_name", "filename", "image", "path")
    for row in rows:
        reference = next(
            (row.get(name) for name in image_keys if isinstance(row.get(name), str)),
            None,
        )
        if not reference:
            continue
        result[_key(reference)] = {
            field: row.get(field)
            for field in (
                "species",
                "domain",
                "dataset_split",
                "annotation_path",
                "annotation_format",
                "capture_timestamp",
                "camera_id",
                "capture_sequence",
                "location_id",
                "group_id",
            )
            if row.get(field) is not None
        }
    return result, []


def parse_dataset_metadata(
    root: Path, structure: DatasetStructure
) -> dict[str, Any]:
    """Return image metadata, annotation records, and explicit parse issues."""
    root = root.resolve()
    metadata: dict[str, dict[str, Any]] = {}
    annotation_records: dict[str, list[dict[str, Any]]] = {}
    missing_image_references: list[str] = []
    errors: list[str] = []
    notes: list[str] = []
    coco_document: dict[str, Any] | None = None
    coco_path: Path | None = None

    folder_adapter = FolderClassificationAdapter(root, structure)
    _merge_records(metadata, folder_adapter.metadata_for_images())

    if structure.annotation_format == "coco":
        for relative in structure.metadata_files:
            candidate = root / relative
            if candidate.suffix.lower() != ".json":
                continue
            try:
                coco_document = read_coco_document(candidate)
                coco_path = candidate
                break
            except ValueError as error:
                errors.append(str(error))
        if coco_document is not None and coco_path is not None:
            adapter_type = (
                CocoCameraTrapsAdapter
                if CocoCameraTrapsAdapter.supports_document(coco_document)
                else CocoAdapter
            )
            coco_adapter = adapter_type(root, structure, coco_path)
            _merge_records(metadata, coco_adapter.metadata_for_images())
            category_names = {
                category.get("id"): category.get("name")
                for category in coco_document.get("categories", [])
                if isinstance(category, dict)
            }
            image_ids_to_paths = {
                image.get("id"): _key(image["file_name"])
                for image in coco_document["images"]
                if isinstance(image.get("file_name"), str)
            }
            for annotation in coco_document["annotations"]:
                image_key = image_ids_to_paths.get(annotation.get("image_id"))
                if image_key is not None:
                    annotation_records.setdefault(image_key, []).append(
                        {
                            "annotation_id": annotation.get("id"),
                            "image_id": annotation.get("image_id"),
                            "category_id": annotation.get("category_id"),
                            "category_name": category_names.get(
                                annotation.get("category_id")
                            ),
                            "bbox": annotation.get("bbox"),
                        }
                    )

    for relative in structure.metadata_files:
        candidate = root / relative
        suffix = candidate.suffix.lower()
        if suffix == ".csv":
            adapter = CsvMetadataAdapter(root, structure, candidate)
            try:
                _merge_records(metadata, adapter.metadata_for_images())
                missing_image_references.extend(adapter.missing_image_references)
                if adapter.unrecognized_columns:
                    notes.append(
                        f"CSV {relative} does not expose a recognized image path column."
                    )
            except (OSError, csv.Error, UnicodeError) as error:
                errors.append(f"Could not parse CSV metadata {relative}: {error}")
        elif suffix == ".json" and candidate != coco_path:
            records, parse_notes = _generic_json_records(candidate)
            annotation_like = (
                "annotation" in {part.lower() for part in Path(relative).parts}
                or "instances" in candidate.stem.lower()
            )
            if annotation_like:
                details = "; ".join(parse_notes) or (
                    "the document was not a recognized COCO images/annotations/categories schema"
                )
                errors.append(
                    f"Unrecognized or invalid annotation JSON {relative}: {details}"
                )
            else:
                _merge_records(metadata, records)
                notes.extend(parse_notes)

    if structure.annotation_format == "yolo":
        yolo_adapter = YoloAdapter(root, structure)
        _merge_records(metadata, yolo_adapter.metadata_for_images())

    return {
        "metadata_by_image": metadata,
        "annotation_records": annotation_records,
        "coco_document": coco_document,
        "coco_path": coco_path,
        "missing_image_references": missing_image_references,
        "errors": errors,
        "notes": notes,
    }
