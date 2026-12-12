"""YOLO text annotation adapter."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from src.data.adapters.base_adapter import DatasetAdapter, DatasetStructure
from src.data.image_metadata import SUPPORTED_IMAGE_SUFFIXES

logger = logging.getLogger(__name__)


class YoloAdapter(DatasetAdapter):
    format_name = "yolo"

    def __init__(self, root: Path, structure: DatasetStructure):
        super().__init__(root, structure)
        self.class_names: list[str] = []
        for relative in structure.metadata_files:
            if Path(relative).name.lower() not in {"data.yaml", "dataset.yaml"}:
                continue
            try:
                with (root / relative).open("r", encoding="utf-8") as file:
                    document = yaml.safe_load(file)
            except (OSError, yaml.YAMLError, UnicodeError):
                continue
            names = document.get("names") if isinstance(document, dict) else None
            if isinstance(names, list):
                self.class_names = [str(name) for name in names]
            elif isinstance(names, dict):
                try:
                    self.class_names = [
                        str(name)
                        for _, name in sorted(names.items(), key=lambda item: int(item[0]))
                    ]
                except (TypeError, ValueError):
                    self.class_names = []
            break

    def label_path(self, image_path: Path) -> Path:
        relative = image_path.relative_to(self.root)
        parts = list(relative.parts)
        lowered = [part.lower() for part in parts]
        if "images" in lowered:
            parts[lowered.index("images")] = "labels"
            return self.root.joinpath(*parts).with_suffix(".txt")
        for index, part in enumerate(lowered):
            if part in {"train", "val", "valid", "test"} and index > 0:
                return self.root / "labels" / part / image_path.with_suffix(".txt").name
        return self.root / "labels" / image_path.with_suffix(".txt").name

    def metadata_for_images(self) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for image in self.root.rglob("*"):
            if not image.is_file():
                continue
            if image.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
                continue
            relative = image.relative_to(self.root)
            labels = [part.lower() for part in relative.parts[:-1]]
            split = next(
                (
                    part
                    for part in labels
                    if part in {"train", "val", "valid", "validation", "test"}
                    or part.startswith(("train", "val", "valid", "test"))
                ),
                None,
            )
            if split:
                normalized_split = (
                    "validation"
                    if split.startswith(("val", "valid"))
                    else "train"
                    if split.startswith("train")
                    else "test"
                )
                entry: dict[str, Any] = {
                    "dataset_split": normalized_split
                }
            else:
                entry = {}
            label_path = self.label_path(image)
            if self.class_names and label_path.is_file():
                try:
                    class_ids = {
                        int(line.split()[0])
                        for line in label_path.read_text(encoding="utf-8").splitlines()
                        if line.split()
                    }
                    species = [
                        self.class_names[class_id]
                        for class_id in sorted(class_ids)
                        if 0 <= class_id < len(self.class_names)
                    ]
                    if species:
                        entry["species"] = (
                            species if len(species) > 1 else species[0]
                        )
                except (OSError, UnicodeError, ValueError, IndexError) as error:
                    logger.warning(
                        "Could not read species IDs from YOLO label %s: %s",
                        label_path,
                        error,
                    )
            if entry:
                result[relative.as_posix()] = entry
        return result
