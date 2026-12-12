"""Bounding-box validation and coordinate conversion helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.annotations.types import ObjectAnnotation

COCO_BOUNDARY_TOLERANCE_PX = 0.01


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_xyxy(
    bbox: Sequence[float],
    image_width: int,
    image_height: int,
    *,
    tolerance_px: float = 0.0,
) -> tuple[float, float, float, float]:
    if len(bbox) != 4 or not all(_finite_number(value) for value in bbox):
        raise ValueError("A bounding box must contain four finite coordinates.")
    if not _finite_number(tolerance_px) or tolerance_px < 0:
        raise ValueError("Bounding-box tolerance must be a finite non-negative value.")
    x_min, y_min, x_max, y_max = (float(value) for value in bbox)
    if (
        image_width <= 0
        or image_height <= 0
        or x_min < -tolerance_px
        or y_min < -tolerance_px
        or x_max > image_width + tolerance_px
        or y_max > image_height + tolerance_px
        or x_max <= x_min
        or y_max <= y_min
    ):
        raise ValueError(
            f"Bounding box {tuple(bbox)} is outside image dimensions "
            f"{image_width}x{image_height} or has no area."
        )
    clipped = (
        min(max(x_min, 0.0), float(image_width)),
        min(max(y_min, 0.0), float(image_height)),
        min(max(x_max, 0.0), float(image_width)),
        min(max(y_max, 0.0), float(image_height)),
    )
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        raise ValueError(
            f"Bounding box {tuple(bbox)} has no area after boundary clamping."
        )
    return clipped


def coco_xywh_to_xyxy(
    bbox: Sequence[float],
    image_width: int,
    image_height: int,
    *,
    tolerance_px: float = COCO_BOUNDARY_TOLERANCE_PX,
) -> tuple[float, float, float, float]:
    """Convert COCO XYWH, clamping only edge noise within ``tolerance_px``.

    The 0.01-pixel default is based on ENA24's measured maximum overflow of
    0.0096 pixels; callers can override it for datasets with other precision.
    """
    if len(bbox) != 4 or not all(_finite_number(value) for value in bbox):
        raise ValueError("A COCO bounding box must contain four finite values.")
    x, y, width, height = (float(value) for value in bbox)
    return validate_xyxy(
        (x, y, x + width, y + height),
        image_width,
        image_height,
        tolerance_px=tolerance_px,
    )


def yolo_to_xyxy(
    bbox: Sequence[float],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    if len(bbox) != 4 or not all(_finite_number(value) for value in bbox):
        raise ValueError("A YOLO box must contain four finite normalized values.")
    center_x, center_y, width, height = (float(value) for value in bbox)
    if (
        width <= 0
        or height <= 0
        or center_x < 0
        or center_x > 1
        or center_y < 0
        or center_y > 1
        or center_x - width / 2 < 0
        or center_y - height / 2 < 0
        or center_x + width / 2 > 1
        or center_y + height / 2 > 1
    ):
        raise ValueError("YOLO box must be positive and fully inside [0, 1].")
    return validate_xyxy(
        (
            (center_x - width / 2) * image_width,
            (center_y - height / 2) * image_height,
            (center_x + width / 2) * image_width,
            (center_y + height / 2) * image_height,
        ),
        image_width,
        image_height,
    )


def xyxy_to_yolo(
    bbox: Sequence[float],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    x_min, y_min, x_max, y_max = validate_xyxy(
        bbox, image_width, image_height
    )
    normalized_x_min = x_min / image_width
    normalized_x_max = x_max / image_width
    normalized_y_min = y_min / image_height
    normalized_y_max = y_max / image_height
    center_x, width = _fit_normalized_axis(
        (normalized_x_min + normalized_x_max) / 2,
        normalized_x_max - normalized_x_min,
    )
    center_y, height = _fit_normalized_axis(
        (normalized_y_min + normalized_y_max) / 2,
        normalized_y_max - normalized_y_min,
    )
    return center_x, center_y, width, height


def _fit_normalized_axis(center: float, size: float) -> tuple[float, float]:
    for _ in range(32):
        if center - size / 2 >= 0 and center + size / 2 <= 1:
            return center, size
        size = math.nextafter(size, 0.0)
        if size <= 0:
            break
    raise ValueError("Bounding box cannot be represented inside normalized bounds.")


def transform_box_to_square(
    bbox: Sequence[float],
    source_width: int,
    source_height: int,
    target_size: int,
    resize_mode: str,
) -> tuple[float, float, float, float]:
    """Apply the same geometric resize used by ImagePreprocessor."""
    x_min, y_min, x_max, y_max = validate_xyxy(
        bbox, source_width, source_height
    )
    if target_size <= 0:
        raise ValueError("target_size must be positive.")
    if resize_mode == "stretch":
        scale_x = target_size / source_width
        scale_y = target_size / source_height
        offset_x = offset_y = 0
    elif resize_mode in {"letterbox", "center_crop"}:
        if resize_mode == "letterbox":
            scale = min(target_size / source_width, target_size / source_height)
        else:
            scale = max(target_size / source_width, target_size / source_height)
        resized_width = max(
            target_size if resize_mode == "center_crop" else 1,
            round(source_width * scale),
        )
        resized_height = max(
            target_size if resize_mode == "center_crop" else 1,
            round(source_height * scale),
        )
        scale_x = resized_width / source_width
        scale_y = resized_height / source_height
        if resize_mode == "letterbox":
            offset_x = -((target_size - resized_width) // 2)
            offset_y = -((target_size - resized_height) // 2)
        else:
            offset_x = (resized_width - target_size) // 2
            offset_y = (resized_height - target_size) // 2
    else:
        raise ValueError(f"Unsupported resize mode: {resize_mode}")

    transformed = (
        x_min * scale_x - offset_x,
        y_min * scale_y - offset_y,
        x_max * scale_x - offset_x,
        y_max * scale_y - offset_y,
    )
    clipped = (
        max(0.0, transformed[0]),
        max(0.0, transformed[1]),
        min(float(target_size), transformed[2]),
        min(float(target_size), transformed[3]),
    )
    return validate_xyxy(clipped, target_size, target_size)


def annotations_to_yolo(
    boxes: list[ObjectAnnotation],
    class_to_id: dict[str, int],
    image_width: int,
    image_height: int,
) -> str:
    rows = []
    for annotation in boxes:
        class_id = class_to_id.get(annotation.class_name)
        if class_id is None:
            raise ValueError(f"No output class ID for {annotation.class_name!r}.")
        center_x, center_y, width, height = xyxy_to_yolo(
            annotation.bbox_xyxy, image_width, image_height
        )
        values = (center_x, center_y, width, height)
        serialized_values = tuple(format(value, ".17g") for value in values)
        yolo_to_xyxy(
            tuple(float(value) for value in serialized_values),
            image_width,
            image_height,
        )
        rows.append(
            f"{class_id} {' '.join(serialized_values)}"
        )
    return "\n".join(rows) + ("\n" if rows else "")


def parse_yolo_text(
    text: str,
    class_names: list[str],
    image_width: int,
    image_height: int,
) -> tuple[list[ObjectAnnotation], list[str]]:
    boxes: list[ObjectAnnotation] = []
    errors: list[str] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            errors.append(f"line {line_number}: expected 5 columns")
            continue
        try:
            class_id = int(parts[0])
            coordinates = [float(part) for part in parts[1:]]
            if class_id < 0 or class_id >= len(class_names):
                raise ValueError(f"class ID {class_id} is not in the class list")
            bbox = yolo_to_xyxy(coordinates, image_width, image_height)
        except ValueError as error:
            errors.append(f"line {line_number}: {error}")
            continue
        boxes.append(
            ObjectAnnotation(
                class_name=class_names[class_id],
                bbox_xyxy=bbox,
                source_class_id=class_id,
            )
        )
    return boxes, errors
