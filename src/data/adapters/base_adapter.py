"""Shared dataset adapter types."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class DatasetStructure:
    dataset_format: str
    confidence: str
    image_count: int
    image_directories: list[str]
    annotation_directories: list[str]
    metadata_files: list[str]
    annotation_format: str | None
    species_labels: list[str]
    domain_labels: list[str]
    splits: list[str]
    top_level_entries: list[str]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DatasetAdapter:
    """Base adapter contract for metadata associated with discovered images."""

    format_name = "custom"

    def __init__(self, root: Path, structure: DatasetStructure):
        self.root = root
        self.structure = structure

    def metadata_for_images(self) -> dict[str, dict[str, Any]]:
        return {}
