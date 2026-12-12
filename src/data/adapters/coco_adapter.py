"""COCO JSON adapter with schema checks before normalization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.adapters.base_adapter import DatasetAdapter


def is_coco_document(document: Any) -> bool:
    if not (
        isinstance(document, dict)
        and isinstance(document.get("images"), list)
        and isinstance(document.get("annotations"), list)
        and isinstance(document.get("categories"), list)
    ):
        return False

    def valid_id(value: Any) -> bool:
        return isinstance(value, (str, int)) and not isinstance(value, bool)

    return (
        all(
            isinstance(item, dict)
            and valid_id(item.get("id"))
            and isinstance(item.get("file_name"), str)
            for item in document["images"]
        )
        and all(
            isinstance(item, dict)
            and valid_id(item.get("id"))
            and isinstance(item.get("name"), str)
            for item in document["categories"]
        )
        and all(
            isinstance(item, dict)
            and valid_id(item.get("image_id"))
            and valid_id(item.get("category_id"))
            for item in document["annotations"]
        )
    )


def read_coco_document(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            document = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid COCO JSON metadata {path}: {error}") from error
    if not is_coco_document(document):
        raise ValueError(
            f"JSON file {path} does not match the inspected COCO images/annotations/categories structure."
        )
    return document


class CocoAdapter(DatasetAdapter):
    format_name = "coco"

    def __init__(self, root: Path, structure, annotation_file: Path | None = None):
        super().__init__(root, structure)
        self.annotation_file = annotation_file
        self.document: dict[str, Any] | None = None

    def metadata_for_images(self) -> dict[str, dict[str, Any]]:
        if self.annotation_file is None:
            return {}
        self.document = read_coco_document(self.annotation_file)
        categories = {
            item.get("id"): item.get("name")
            for item in self.document["categories"]
            if isinstance(item.get("name"), str)
        }
        annotations: dict[Any, set[str]] = {}
        for annotation in self.document["annotations"]:
            category = categories.get(annotation.get("category_id"))
            if category:
                annotations.setdefault(annotation.get("image_id"), set()).add(category)

        result: dict[str, dict[str, Any]] = {}
        for item in self.document["images"]:
            filename = item.get("file_name")
            if not isinstance(filename, str):
                continue
            key = Path(filename).as_posix()
            species = sorted(annotations.get(item.get("id"), set()))
            result[key] = {
                "species": species if len(species) > 1 else species[0] if species else None,
                "image_width": item.get("width"),
                "image_height": item.get("height"),
                "annotation_path": self.annotation_file.relative_to(self.root).as_posix(),
                "annotation_format": "coco",
                "capture_timestamp": item.get("date_captured"),
                "dataset_split": item.get("split"),
                "capture_sequence": (
                    item.get("capture_sequence")
                    or item.get("sequence_id")
                    or item.get("seq_id")
                ),
                "location_id": item.get("location_id") or item.get("location"),
                "group_id": item.get("group_id") or item.get("event_id"),
            }
        return result
