"""Render object annotations onto copies of images for manual review."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from src.annotations.types import ObjectAnnotation


_PALETTE = ((255, 64, 64), (64, 180, 90), (50, 120, 255), (230, 160, 30))


def visualize_annotations(
    image_path: str | Path,
    annotations: list[ObjectAnnotation],
    class_to_id: dict[str, int],
    output_path: str | Path,
) -> Path:
    """Write a labeled preview without changing the source image."""
    source = Path(image_path)
    output = Path(output_path)
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    draw = ImageDraw.Draw(image)
    for annotation in annotations:
        if annotation.class_name not in class_to_id:
            raise ValueError(f"No class ID for annotation {annotation.class_name!r}.")
        color = _PALETTE[class_to_id[annotation.class_name] % len(_PALETTE)]
        draw.rectangle(
            annotation.bbox_xyxy,
            outline=color,
            width=max(2, image.width // 300),
        )
        draw.text(
            (annotation.bbox_xyxy[0] + 2, annotation.bbox_xyxy[1] + 2),
            annotation.class_name,
            fill=color,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="JPEG", quality=90)
    return output
