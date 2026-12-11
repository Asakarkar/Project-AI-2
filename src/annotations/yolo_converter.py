"""YOLO label file parsing and writing helpers."""

from __future__ import annotations

from pathlib import Path

from src.annotations.box_validator import annotations_to_yolo, parse_yolo_text
from src.annotations.types import ObjectAnnotation


def read_yolo_label(
    path: str | Path,
    class_names: list[str],
    image_width: int,
    image_height: int,
) -> tuple[list[ObjectAnnotation], list[str]]:
    label_path = Path(path)
    try:
        text = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        return [], [f"Cannot read YOLO label {label_path}: {error}"]
    return parse_yolo_text(text, class_names, image_width, image_height)


def write_yolo_label(
    boxes: list[ObjectAnnotation],
    class_to_id: dict[str, int],
    image_width: int,
    image_height: int,
) -> str:
    return annotations_to_yolo(boxes, class_to_id, image_width, image_height)
