"""Deterministic CSV manifest writer for normalized dataset records."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from src.data.metadata_parser import CANONICAL_FIELDS


def write_manifest(records: Iterable[dict[str, Any]], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CANONICAL_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = {field: record.get(field) for field in CANONICAL_FIELDS}
            if isinstance(row.get("species"), (list, tuple, set)):
                row["species"] = json.dumps(sorted(row["species"]), ensure_ascii=False)
            writer.writerow(
                {
                    key: "" if value is None else value
                    for key, value in row.items()
                }
            )
    return path
