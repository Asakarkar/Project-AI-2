"""Convert the ENA24 COCO annotations into YOLO labels."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from src.annotations.box_validator import (
    COCO_BOUNDARY_TOLERANCE_PX,
    coco_xywh_to_xyxy,
)
from src.annotations.types import ObjectAnnotation
from src.annotations.yolo_converter import write_yolo_label


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="datasets/raw")
    parser.add_argument(
        "--manifest",
        default="datasets/processed/ena24_manifest.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="datasets/processed/ena24_yolo",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    raw_dir = Path(args.raw_dir).expanduser().resolve()
    json_path = raw_dir / "ena24.json"
    manifest_path = Path(args.manifest).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    try:
        output_dir.relative_to(raw_dir)
    except ValueError:
        pass
    else:
        raise ValueError("YOLO output directory must be outside the raw dataset.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"YOLO output directory is not empty: {output_dir}. "
            "Choose a new output directory."
        )

    data = json.loads(json_path.read_text(encoding="utf-8"))
    categories = sorted(data["categories"], key=lambda category: category["id"])
    category_map = {
        category["id"]: index
        for index, category in enumerate(categories)
    }
    category_names = {
        category["id"]: category["name"]
        for category in categories
    }
    class_to_id = {
        category["name"]: index
        for index, category in enumerate(categories)
    }
    if len(class_to_id) != len(categories):
        raise ValueError("ENA24 category names must be unique for YOLO label mapping.")

    matched_images: dict[str, dict[str, str | int]] = {}
    with manifest_path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            image_id = row["image_id"]
            matched_images[image_id] = {
                "file_name": row["file_name"],
                "width": int(row["width"]),
                "height": int(row["height"]),
            }

    annotations_by_image: dict[str, list[dict]] = defaultdict(list)
    for annotation in data["annotations"]:
        image_id = str(annotation["image_id"])
        if image_id in matched_images:
            annotations_by_image[image_id].append(annotation)

    labels_by_image: dict[str, str] = {}
    for image_id, image in matched_images.items():
        width = int(image["width"])
        height = int(image["height"])
        boxes = []
        for annotation in annotations_by_image[image_id]:
            category_id = annotation["category_id"]
            class_name = category_names.get(category_id)
            if class_name is None or category_id not in category_map:
                raise ValueError(
                    f"Annotation {annotation.get('id')!r} references unknown "
                    f"category {category_id!r}."
                )
            source_bbox = annotation["bbox"]
            try:
                bbox_xyxy = coco_xywh_to_xyxy(
                    source_bbox,
                    width,
                    height,
                    tolerance_px=COCO_BOUNDARY_TOLERANCE_PX,
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid ENA24 annotation {annotation.get('id')!r} for image "
                    f"{image_id!r}: {error}"
                ) from error
            boxes.append(
                ObjectAnnotation(
                    class_name=class_name,
                    bbox_xyxy=bbox_xyxy,
                    source_class_id=category_id,
                    source_bbox_xywh=tuple(float(value) for value in source_bbox),
                )
            )
        labels_by_image[image_id] = write_yolo_label(
            boxes,
            class_to_id,
            width,
            height,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    label_dir = output_dir / "labels"
    label_dir.mkdir()
    for image_id, label_text in labels_by_image.items():
        label_path = label_dir / (
            Path(str(matched_images[image_id]["file_name"])).stem + ".txt"
        )
        if label_path.exists():
            raise ValueError(f"Multiple ENA24 images map to the same label: {label_path}")
        label_path.write_text(label_text, encoding="utf-8")

    (output_dir / "classes.txt").write_text(
        "\n".join(category["name"] for category in categories),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "matched_images": len(matched_images),
                "label_files": len(labels_by_image),
                "classes": len(categories),
                "output_dir": str(output_dir),
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
