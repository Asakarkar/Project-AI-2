"""Generic CSV metadata adapter using recognized canonical column aliases."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from src.data.adapters.base_adapter import DatasetAdapter

ALIASES = {
    "image_path": {"image_path", "path", "image", "file_name", "filename", "image_filename"},
    "species": {"species", "category", "class", "label", "common_name"},
    "domain": {"domain", "time_of_day", "timeofday", "day_night", "period"},
    "dataset_split": {"dataset_split", "split", "subset"},
    "annotation_path": {"annotation_path", "label_path", "annotation", "labels"},
    "annotation_format": {"annotation_format", "format"},
    "capture_timestamp": {"capture_timestamp", "timestamp", "datetime", "date_captured"},
    "camera_id": {"camera_id", "camera", "station_id", "trap_id"},
    "capture_sequence": {
        "capture_sequence",
        "sequence_id",
        "seq_id",
        "capture_event_id",
        "event_id",
    },
    "location_id": {"location_id", "location", "site_id"},
    "group_id": {"group_id", "capture_group"},
}


class CsvMetadataAdapter(DatasetAdapter):
    format_name = "csv_metadata"

    def __init__(self, root: Path, structure, csv_path: Path):
        super().__init__(root, structure)
        self.csv_path = csv_path
        self.missing_image_references: list[str] = []
        self.unrecognized_columns: list[str] = []

    def metadata_for_images(self) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames:
                self.unrecognized_columns = []
                return result
            canonical_columns: dict[str, str] = {}
            for column in reader.fieldnames:
                normalized = column.strip().lower().replace("-", "_").replace(" ", "_")
                for canonical, aliases in ALIASES.items():
                    if normalized in aliases:
                        canonical_columns[canonical] = column
                        break
            image_column = canonical_columns.get("image_path")
            self.unrecognized_columns = (
                [] if image_column else list(reader.fieldnames)
            )
            if image_column is None:
                return result

            for row in reader:
                raw_path = (row.get(image_column) or "").strip()
                if not raw_path:
                    self.missing_image_references.append("")
                    continue
                key = Path(raw_path.replace("\\", "/")).as_posix()
                while key.startswith("./"):
                    key = key[2:]
                metadata: dict[str, Any] = {}
                for canonical, column in canonical_columns.items():
                    if canonical == "image_path":
                        continue
                    value = (row.get(column) or "").strip()
                    if value:
                        metadata[canonical] = value
                result[key] = metadata
        return result
