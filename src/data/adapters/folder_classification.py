"""Metadata adapter for folder-based species or domain classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.data.adapters.base_adapter import DatasetAdapter
from src.data.image_metadata import SUPPORTED_IMAGE_SUFFIXES

_DAY = {"day", "daytime", "diurnal"}
_NIGHT = {"night", "nighttime", "nocturnal"}
_SPLITS = {"train", "training", "val", "valid", "validation", "test"}


class FolderClassificationAdapter(DatasetAdapter):
    format_name = "folder_classification"

    def metadata_for_images(self) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        species_set = set(self.structure.species_labels)
        for image in self.root.rglob("*"):
            if not image.is_file():
                continue
            if image.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
                continue
            relative = image.relative_to(self.root)
            parts = [part.lower() for part in relative.parts[:-1]]
            entry: dict[str, Any] = {}
            domain = next(
                (part for part in parts if part in _DAY | _NIGHT),
                None,
            )
            if domain:
                entry["domain"] = "day" if domain in _DAY else "night"
            split = next((part for part in parts if part in _SPLITS), None)
            if split:
                entry["dataset_split"] = (
                    "validation" if split in {"val", "valid", "validation"} else split
                )
            labels = [part for part in relative.parts[:-1] if part in species_set]
            if labels:
                entry["species"] = labels[-1]
            if entry:
                result[relative.as_posix()] = entry
        return result
