"""Content duplicate detection using streamed SHA-256 checksums."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def find_duplicates(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_checksum: dict[str, list[str]] = defaultdict(list)
    for record in records:
        checksum = record.get("checksum")
        if checksum:
            by_checksum[checksum].append(record["image_path"])
    return [
        {"checksum": checksum, "image_paths": sorted(paths), "count": len(paths)}
        for checksum, paths in sorted(by_checksum.items())
        if len(paths) > 1
    ]
