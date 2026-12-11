"""Canonical annotation records shared by format adapters."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ObjectAnnotation:
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    source_class_id: int | str | None = None
    source_bbox_xywh: tuple[float, ...] | None = None
    source_annotation_id: int | str | None = None


@dataclass
class ImageAnnotations:
    image_path: str
    width: int
    height: int
    boxes: list[ObjectAnnotation] = field(default_factory=list)
    image_labels: list[str] = field(default_factory=list)
    annotation_present: bool = False
    annotation_format: str | None = None
    dataset_split: str | None = None
    errors: list[str] = field(default_factory=list)
    source_image_id: int | str | None = None

