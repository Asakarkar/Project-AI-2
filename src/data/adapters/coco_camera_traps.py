"""Optional COCO Camera Traps metadata adapter.

The adapter only maps fields it actually observes in the inspected JSON. It
does not infer day/night labels or interpret unknown fields.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.data.adapters.base_adapter import DatasetStructure
from src.data.adapters.coco_adapter import CocoAdapter

_TIMESTAMP_FIELDS = ("capture_timestamp", "datetime", "timestamp", "date_captured")
_CAMERA_FIELDS = ("camera_id", "camera", "station_id")


class CocoCameraTrapsAdapter(CocoAdapter):
    """Adds conservative camera/timestamp field extraction to COCO records."""

    format_name = "coco_camera_traps"

    @staticmethod
    def supports_document(document: Any) -> bool:
        if not isinstance(document, dict) or not isinstance(document.get("images"), list):
            return False
        image_fields = {
            key
            for item in document["images"]
            if isinstance(item, dict)
            for key in item
        }
        return bool(
            image_fields.intersection(
                {"seq_id", "location", "camera_id", "camera", "station_id"}
            )
        )

    def __init__(
        self,
        root: Path,
        structure: DatasetStructure,
        annotation_file: Path | None = None,
    ):
        super().__init__(root, structure, annotation_file)

    def metadata_for_images(self) -> dict[str, dict[str, Any]]:
        result = super().metadata_for_images()
        if self.document is None:
            return result
        for item in self.document["images"]:
            filename = item.get("file_name")
            if not isinstance(filename, str):
                continue
            entry = result.setdefault(Path(filename).as_posix(), {})
            if not entry.get("capture_timestamp"):
                for field in _TIMESTAMP_FIELDS:
                    value = item.get(field)
                    if value not in (None, ""):
                        entry["capture_timestamp"] = value
                        break
            if not entry.get("camera_id"):
                for field in _CAMERA_FIELDS:
                    value = item.get(field)
                    if value not in (None, ""):
                        entry["camera_id"] = value
                        break
        return result
