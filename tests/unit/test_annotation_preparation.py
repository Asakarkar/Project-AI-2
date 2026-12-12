import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from src.annotations.annotation_manager import (
    prepare_detection_dataset,
    validate_synthetic_geometry,
)
from src.annotations.box_validator import (
    coco_xywh_to_xyxy,
    parse_yolo_text,
    transform_box_to_square,
    xyxy_to_yolo,
    yolo_to_xyxy,
)
from src.annotations.coco_parser import parse_coco_annotations
from src.annotations.types import ObjectAnnotation
from src.data.image_metadata import sha256_file
from src.annotations.yolo_converter import write_yolo_label
from src.cli import _direct_stages, build_parser as build_project_parser
from scripts.convert_ena24_to_yolo import main as convert_ena24_to_yolo_main
from scripts.prepare_annotations import main as prepare_annotations_main


def _texture_image(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    image = Image.fromarray(pixels, "RGB")
    draw = ImageDraw.Draw(image)
    draw.ellipse((25, 20, 72, 78), outline=(255, 255, 255), width=3)
    draw.rectangle((8, 8, 30, 30), fill=(240, 30, 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _yolo_dataset(root: Path) -> dict[str, Path]:
    records = {}
    for split in ("train", "val", "test"):
        input_folder = {
            "train": "train2017",
            "val": "val2017",
            "test": "test2017",
        }[split]
        image_path = root / "images" / input_folder / f"{split}_lion.png"
        _texture_image(image_path, seed=len(records))
        label_path = root / "labels" / input_folder / f"{split}_lion.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        records[split] = image_path
    (root / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": ["lion"],
            }
        ),
        encoding="utf-8",
    )
    return records


def test_box_conversions_validate_coordinates_and_resize_modes():
    box = coco_xywh_to_xyxy([10, 5, 20, 15], 80, 60)
    assert box == (10.0, 5.0, 30.0, 20.0)
    normalized = xyxy_to_yolo(box, 80, 60)
    assert yolo_to_xyxy(normalized, 80, 60) == pytest.approx(box)
    assert transform_box_to_square(box, 80, 60, 120, "letterbox") == pytest.approx(
        (15, 22.5, 45, 45)
    )
    with pytest.raises(ValueError, match="outside image"):
        coco_xywh_to_xyxy([70, 5, 20, 15], 80, 60)


def _round_trip_coco_box(bbox, image_width, image_height):
    expected_xyxy = coco_xywh_to_xyxy(bbox, image_width, image_height)
    annotation = ObjectAnnotation(
        class_name="animal",
        bbox_xyxy=expected_xyxy,
        source_class_id=17,
        source_bbox_xywh=tuple(float(value) for value in bbox),
    )
    label = write_yolo_label(
        [annotation],
        {"animal": 5},
        image_width,
        image_height,
    )
    class_names = [f"class_{index}" for index in range(5)] + ["animal"]
    parsed, errors = parse_yolo_text(label, class_names, image_width, image_height)
    assert errors == []
    assert len(parsed) == 1
    assert label.split()[0] == "5"
    return expected_xyxy, parsed[0].bbox_xyxy


@pytest.mark.parametrize(
    "bbox",
    (
        [0, 100, 10, 20],
        [990, 100, 10, 20],
        [200, 0, 20, 10],
        [200, 590, 20, 10],
    ),
)
def test_yolo_round_trip_preserves_boxes_touching_each_image_boundary(bbox):
    expected, reconstructed = _round_trip_coco_box(bbox, 1000, 600)

    assert reconstructed == pytest.approx(expected, abs=1e-10)


def test_coco_tiny_overflow_is_clamped_and_original_xywh_is_retained():
    source_bbox = [998, 20, 2.0096, 10]
    expected, reconstructed = _round_trip_coco_box(source_bbox, 1000, 600)
    annotation = ObjectAnnotation(
        class_name="animal",
        bbox_xyxy=expected,
        source_class_id=17,
        source_bbox_xywh=tuple(source_bbox),
    )

    assert expected == (998.0, 20.0, 1000.0, 30.0)
    assert reconstructed == pytest.approx(expected, abs=1e-10)
    assert annotation.source_bbox_xywh == tuple(source_bbox)


def test_coco_boundary_tolerance_is_configurable_and_rejects_real_overflow():
    assert coco_xywh_to_xyxy([9, 1, 1.0096, 2], 10, 10) == (
        9.0,
        1.0,
        10.0,
        3.0,
    )
    assert coco_xywh_to_xyxy(
        [9, 1, 1.015, 2], 10, 10, tolerance_px=0.02
    ) == (9.0, 1.0, 10.0, 3.0)
    with pytest.raises(ValueError, match="outside image"):
        coco_xywh_to_xyxy([9, 1, 1.0101, 2], 10, 10)
    with pytest.raises(ValueError, match="outside image"):
        coco_xywh_to_xyxy([9, 1, 1.015, 2], 10, 10, tolerance_px=0.005)
    with pytest.raises(ValueError, match="outside image"):
        coco_xywh_to_xyxy([-0.02, 1, 1, 2], 10, 10)


def test_yolo_round_trip_preserves_small_box_on_non_square_image():
    source_bbox = [123.456789, 45.678912, 0.001, 0.002]
    expected, reconstructed = _round_trip_coco_box(source_bbox, 1000, 600)

    assert reconstructed == pytest.approx(expected, abs=1e-9)


def test_yolo_serialization_uses_round_trip_safe_precision():
    expected, reconstructed = _round_trip_coco_box(
        [123.456789123, 234.567891234, 56.789123456, 34.567891234],
        1000,
        600,
    )

    assert reconstructed == pytest.approx(expected, abs=1e-10)


def test_ena24_converter_uses_shared_tolerant_round_trip_and_new_output(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "ena24.json").write_text(
        json.dumps(
            {
                "images": [],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": "image-1",
                        "category_id": 10,
                        "bbox": [998, 20, 2.0096, 10],
                    }
                ],
                "categories": [
                    {"id": 2, "name": "zebra"},
                    {"id": 10, "name": "lion"},
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text(
        "image_id,file_name,width,height\nimage-1,ena24/animal.jpg,1000,600\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "new-yolo"

    exit_code = convert_ena24_to_yolo_main(
        [
            "--raw-dir",
            str(raw_dir),
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    classes = (output_dir / "classes.txt").read_text(encoding="utf-8").splitlines()
    assert classes == ["zebra", "lion"]
    label = (output_dir / "labels" / "animal.txt").read_text(encoding="utf-8")
    assert label.startswith("1 ")
    parsed, errors = parse_yolo_text(label, classes, 1000, 600)
    assert errors == []
    assert parsed[0].bbox_xyxy == pytest.approx((998, 20, 1000, 30), abs=1e-10)


def test_yolo_workflow_maps_classes_and_preserves_explicit_partitions(tmp_path):
    source = tmp_path / "annotated"
    image_paths = _yolo_dataset(source)
    mapping = tmp_path / "mapping.yaml"
    mapping.write_text("mapping:\n  lion: mammal\n", encoding="utf-8")

    output = tmp_path / "detection"
    summary = prepare_detection_dataset(
        source,
        output,
        class_mapping_path=mapping,
        preview_limit=2,
    )

    assert summary["class_names"] == ["mammal"]
    assert summary["real_images_by_split"] == {
        "train": 1,
        "validation": 1,
        "test": 1,
    }
    data = yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))
    assert data["names"] == ["mammal"]
    assert data["val"] == "images/val"
    for split, image_path in image_paths.items():
        target_split = "val" if split == "val" else split
        image_files = list((output / "images" / target_split).iterdir())
        assert len(image_files) == 1
        label_path = next((output / "labels" / target_split).glob("*.txt"))
        assert label_path.read_text(encoding="utf-8").startswith("0 ")
        assert image_path.is_file()
    assert (output / "manifest.csv").is_file()
    assert (output / "class_distribution.csv").is_file()
    assert (output / "annotation_validation.json").is_file()
    assert list((output / "visualizations" / "annotations").glob("*.jpg"))

    with (output / "manifest.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 3
    assert {row["source_kind"] for row in rows} == {"real"}
    assert {row["domain"] for row in rows} == {"unknown"}
    assert all(row["box_count"] == "1" for row in rows)


def test_prepare_annotations_cli_runs_complete_local_workflow(tmp_path, capsys):
    source = tmp_path / "annotated"
    _yolo_dataset(source)
    output = tmp_path / "cli-output"

    exit_code = prepare_annotations_main(
        [
            "--input",
            str(source),
            "--output",
            str(output),
            "--profile",
            "local",
            "--preview-limit",
            "0",
        ]
    )

    assert exit_code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["class_names"] == ["lion"]
    assert (output / "data.yaml").is_file()
    assert (output / "annotation_validation.json").is_file()


def test_prepare_yolo_project_cli_forwards_split_options(tmp_path):
    source = tmp_path / "annotated"
    source.mkdir()
    output = tmp_path / "detection"
    args = build_project_parser().parse_args(
        [
            "prepare-yolo",
            "--input",
            str(source),
            "--output",
            str(output),
            "--seed",
            "42",
            "--train-fraction",
            "0.7",
            "--validation-fraction",
            "0.15",
            "--test-fraction",
            "0.15",
            "--group-fields",
            "checksum",
            "--preview-limit",
            "24",
        ]
    )

    _, stages = _direct_stages(args)
    command = list(stages[0].command)

    assert stages[0].name == "prepare_yolo"
    assert command[command.index("--seed") + 1] == "42"
    assert command[command.index("--train-fraction") + 1] == "0.7"
    assert command[command.index("--validation-fraction") + 1] == "0.15"
    assert command[command.index("--test-fraction") + 1] == "0.15"
    assert command[command.index("--group-fields") + 1] == "checksum"
    assert command[command.index("--preview-limit") + 1] == "24"


def test_coco_preparation_preserves_categories_and_reports_missing_and_empty(
    tmp_path,
):
    source = tmp_path / "raw"
    image_root = source / "ena24"
    image_records = []
    annotations = []
    for index in range(22):
        image_path = image_root / f"{index:02}.png"
        if index == 21:
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes((image_root / "20.png").read_bytes())
        else:
            _texture_image(image_path, seed=index)
        image_records.append(
            {
                "id": str(index),
                "file_name": image_path.name,
                "width": 96,
                "height": 96,
            }
        )
        if index:
            annotations.append(
                {
                    "id": f"annotation-{index}",
                    "image_id": str(index),
                    "category_id": 10 if index % 2 else 2,
                    "bbox": [8, 8, 50, 45],
                }
            )
    image_records.append(
        {
            "id": "missing-image",
            "file_name": "missing.jpg",
            "width": 96,
            "height": 96,
        }
    )
    annotations.append(
        {
            "id": "missing-annotation",
            "image_id": "missing-image",
            "category_id": 2,
            "bbox": [8, 8, 50, 45],
        }
    )
    source.mkdir(parents=True, exist_ok=True)
    (source / "ena24.json").write_text(
        json.dumps(
            {
                "images": image_records,
                "annotations": annotations,
                "categories": [
                    {"id": 10, "name": "Zebra"},
                    {"id": 2, "name": "Lion"},
                ],
            }
        ),
        encoding="utf-8",
    )

    output = tmp_path / "ena24_detection"
    summary = prepare_detection_dataset(
        source,
        output,
        split_fractions={"train": 0.7, "validation": 0.15, "test": 0.15},
        seed=42,
        group_fields=("checksum",),
        preview_limit=20,
    )

    assert summary["valid"] is True
    assert summary["output_dataset_validation"]["image_count"] == 22
    assert summary["output_dataset_validation"]["warning_count"] == 1
    assert summary["output_dataset_validation"]["warnings"][0]["type"] == "empty_label"
    assert summary["class_names"] == ["Lion", "Zebra"]
    assert summary["missing_image_reference_count"] == 1
    assert summary["invalid_box_count"] == 0
    assert summary["duplicate_image_hashes_across_splits"] == 0
    assert summary["missing_label_count"] == 0
    assert summary["unmatched_label_count"] == 0
    assert summary["yolo_normalized_validation_error_count"] == 0
    assert summary["visualization_count"] == 20
    assert set(summary["visualization_categories"]) == {"Lion", "Zebra"}
    assert sum(summary["real_images_by_split"].values()) == 22
    assert sum(summary["annotations_by_split"].values()) == 21
    assert sum(summary["empty_labels_by_split"].values()) == 1
    assert sum(
        1
        for split in ("train", "val", "test")
        for _ in (output / "labels" / split).glob("*.txt")
    ) == 22
    assert len(list((output / "visualizations" / "annotations").glob("*.jpg"))) == 20
    assert (output / "reports" / "annotation_validation.json").is_file()
    assert (output / "reports" / "class_distribution.csv").is_file()

    empty_labels = [
        path
        for split in ("train", "val", "test")
        for path in (output / "labels" / split).glob("*.txt")
        if not path.read_text(encoding="utf-8").strip()
    ]
    assert len(empty_labels) == 1
    data_yaml = yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))
    assert data_yaml["names"] == ["Lion", "Zebra"]
    assert data_yaml["train"] == "images/train"
    assert data_yaml["val"] == "images/val"
    assert data_yaml["test"] == "images/test"

    with (output / "manifest.csv").open(encoding="utf-8", newline="") as file:
        manifest_rows = list(csv.DictReader(file))
    duplicate_source_splits = {
        row["split"]
        for row in manifest_rows
        if row["source_image_path"] in {"ena24/20.png", "ena24/21.png"}
    }
    assert len(duplicate_source_splits) == 1
    assert summary["split_seed"] == 42
    assert summary["split_fractions"] == {
        "train": 0.7,
        "validation": 0.15,
        "test": 0.15,
    }


def test_prepare_detection_dataset_refuses_existing_empty_output(tmp_path):
    source = tmp_path / "annotated"
    source.mkdir()
    output = tmp_path / "existing-output"
    output.mkdir()

    with pytest.raises(FileExistsError, match="already exists"):
        prepare_detection_dataset(source, output)


def test_classification_labels_never_become_detection_boxes(tmp_path):
    source = tmp_path / "classification"
    for index, species in enumerate(("lion", "lion", "zebra", "zebra")):
        _texture_image(source / species / f"image_{index}.png", seed=index)
    output = tmp_path / "detection"

    summary = prepare_detection_dataset(source, output, preview_limit=0)

    assert summary["class_names"] == []
    assert summary["classification_only_count"] == 4
    assert summary["included_real_count"] == 0
    assert summary["missing_annotation_count"] == 0
    assert any(
        warning["type"] == "image_level_label_not_box"
        for warning in summary["warnings"]
    )
    assert yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))["names"] == []
    assert not list((output / "images").rglob("*.png"))


def test_coco_boxes_convert_and_invalid_boxes_are_excluded(tmp_path):
    source = tmp_path / "coco"
    image_files = []
    images = []
    annotations = []
    for index, split in enumerate(("train", "val", "test", "train")):
        image_path = source / "images" / f"animal_{index}.png"
        _texture_image(image_path, seed=index)
        image_files.append(image_path)
        images.append(
            {
                "id": index + 1,
                "file_name": f"images/animal_{index}.png",
                "width": 96,
                "height": 96,
                "split": split,
            }
        )
        bbox = [10, 20, 30, 25] if index < 3 else [90, 20, 30, 25]
        annotations.append(
            {
                "id": index + 1,
                "image_id": index + 1,
                "category_id": 17,
                "bbox": bbox,
            }
        )
    (source / "annotations").mkdir(parents=True)
    (source / "annotations" / "instances.json").write_text(
        json.dumps(
            {
                "images": images,
                "annotations": annotations,
                "categories": [{"id": 17, "name": "elephant"}],
            }
        ),
        encoding="utf-8",
    )

    output = tmp_path / "detection"
    summary = prepare_detection_dataset(source, output, preview_limit=0)

    assert summary["class_names"] == ["elephant"]
    assert summary["included_real_count"] == 3
    assert summary["invalid_annotation_count"] == 1
    assert any(
        error["type"] == "invalid_annotation"
        for error in summary["errors"]
    )
    train_label = next((output / "labels" / "train").glob("*.txt"))
    values = [float(part) for part in train_label.read_text().split()[1:]]
    assert values == pytest.approx([0.26041667, 0.33854167, 0.3125, 0.26041667])
    assert all(path.is_file() for path in image_files)


def test_coco_parser_resolves_unique_basename_in_nested_directory_and_preserves_ids(
    tmp_path,
):
    image_path = tmp_path / "ena24" / "1.png"
    image_path.parent.mkdir()
    Image.new("RGB", (12, 8)).save(image_path)
    document = {
        "images": [
            {"id": "original-image-id", "file_name": "1.png", "width": 12, "height": 8}
        ],
        "annotations": [
            {
                "id": 29,
                "image_id": "original-image-id",
                "category_id": 17,
                "bbox": [1, 1, 3, 2],
            }
        ],
        "categories": [{"id": 17, "name": "animal"}],
    }

    records, errors = parse_coco_annotations(tmp_path, document)

    assert errors == []
    assert list(records) == ["ena24/1.png"]
    assert records["ena24/1.png"].source_image_id == "original-image-id"
    assert records["ena24/1.png"].boxes[0].source_class_id == 17
    assert records["ena24/1.png"].boxes[0].source_bbox_xywh == (1.0, 1.0, 3.0, 2.0)


def test_coco_parser_prefers_exact_relative_path_when_basename_is_ambiguous(tmp_path):
    exact_image = tmp_path / "images" / "1.png"
    other_image = tmp_path / "other" / "1.png"
    exact_image.parent.mkdir()
    other_image.parent.mkdir()
    Image.new("RGB", (12, 8)).save(exact_image)
    Image.new("RGB", (12, 8)).save(other_image)
    document = {
        "images": [
            {"id": 1, "file_name": "images/1.png", "width": 12, "height": 8}
        ],
        "annotations": [],
        "categories": [{"id": 17, "name": "animal"}],
    }

    records, errors = parse_coco_annotations(tmp_path, document)

    assert errors == []
    assert list(records) == ["images/1.png"]


def test_coco_parser_keeps_absolute_references_inside_dataset_root(tmp_path):
    image_path = tmp_path / "nested" / "1.png"
    image_path.parent.mkdir()
    Image.new("RGB", (12, 8)).save(image_path)
    document = {
        "images": [
            {
                "id": 1,
                "file_name": str(image_path),
                "width": 12,
                "height": 8,
            }
        ],
        "annotations": [],
        "categories": [{"id": 17, "name": "animal"}],
    }

    records, errors = parse_coco_annotations(tmp_path, document)

    assert errors == []
    assert list(records) == ["nested/1.png"]


def test_coco_parser_reports_missing_image(tmp_path):
    document = {
        "images": [{"id": 1, "file_name": "missing.png", "width": 12, "height": 8}],
        "annotations": [],
        "categories": [{"id": 17, "name": "animal"}],
    }

    records, errors = parse_coco_annotations(tmp_path, document)

    assert "COCO image reference does not exist: missing.png" in errors
    assert records["missing.png"].source_image_id == 1


def test_coco_parser_rejects_ambiguous_basename(tmp_path):
    for folder in ("first", "second"):
        image_path = tmp_path / folder / "1.png"
        image_path.parent.mkdir()
        Image.new("RGB", (12, 8)).save(image_path)
    document = {
        "images": [{"id": 1, "file_name": "1.png", "width": 12, "height": 8}],
        "annotations": [],
        "categories": [{"id": 17, "name": "animal"}],
    }

    records, errors = parse_coco_annotations(tmp_path, document)

    assert records == {}
    assert any("Ambiguous COCO image basename '1.png'" in error for error in errors)


def test_coco_parser_reports_actual_dimension_mismatch(tmp_path):
    image_path = tmp_path / "nested" / "1.png"
    image_path.parent.mkdir()
    Image.new("RGB", (12, 8)).save(image_path)
    document = {
        "images": [{"id": "image-1", "file_name": "1.png", "width": 10, "height": 8}],
        "annotations": [
            {
                "id": 2,
                "image_id": "image-1",
                "category_id": 17,
                "bbox": [1, 1, 3, 2],
            }
        ],
        "categories": [{"id": 17, "name": "animal"}],
    }

    records, errors = parse_coco_annotations(tmp_path, document)

    assert errors == []
    annotation = records["nested/1.png"]
    assert annotation.errors == [
        "COCO metadata image dimensions 10x8 do not match actual image dimensions 12x8."
    ]
    assert (annotation.width, annotation.height) == (12, 8)


def test_coco_preparation_reuses_inspected_paths_for_nested_basename_references(tmp_path):
    source = tmp_path / "dataset"
    image_dir = source / "ena24"
    images = []
    annotations = []
    for index in range(3):
        _texture_image(image_dir / f"animal_{index}.png", seed=index + 10)
        images.append(
            {
                "id": f"image-{index}",
                "file_name": f"animal_{index}.png",
                "width": 96,
                "height": 96,
            }
        )
        annotations.append(
            {
                "id": index + 1,
                "image_id": f"image-{index}",
                "category_id": 17,
                "bbox": [10, 20, 30, 25],
            }
        )
    annotation_dir = source / "annotations"
    annotation_dir.mkdir(parents=True)
    (annotation_dir / "instances.json").write_text(
        json.dumps(
            {
                "images": images,
                "annotations": annotations,
                "categories": [{"id": 17, "name": "elephant"}],
            }
        ),
        encoding="utf-8",
    )

    summary = prepare_detection_dataset(
        source,
        tmp_path / "detection",
        preview_limit=0,
    )

    assert summary["included_real_count"] == 3
    assert summary["invalid_annotation_count"] == 0
    assert summary["errors"] == []


def test_synthetic_geometry_screen_detects_identity_and_translation(tmp_path):
    source = tmp_path / "source.png"
    unchanged = tmp_path / "unchanged.png"
    shifted = tmp_path / "shifted.png"
    _texture_image(source, seed=18)
    unchanged.write_bytes(source.read_bytes())
    with Image.open(source) as image:
        shifted_image = np.roll(np.asarray(image), shift=8, axis=1)
    Image.fromarray(shifted_image).save(shifted)

    same_result = validate_synthetic_geometry(
        source,
        unchanged,
        resolution=96,
        resize_mode="stretch",
        source_boxes=[(10, 10, 86, 86)],
        source_width=96,
        source_height=96,
    )
    shifted_result = validate_synthetic_geometry(
        source,
        shifted,
        resolution=96,
        resize_mode="stretch",
        source_boxes=[(10, 10, 86, 86)],
        source_width=96,
        source_height=96,
    )

    assert same_result["status"] == "geometry_preserved"
    assert shifted_result["status"] == "geometry_changed"


def test_automatic_synthetic_boxes_require_geometry_alignment(tmp_path):
    source = tmp_path / "annotated"
    source_images = _yolo_dataset(source)
    generated_root = tmp_path / "synthetic"
    images_dir = generated_root / "images"
    metadata_dir = generated_root / "metadata"
    images_dir.mkdir(parents=True)
    metadata_dir.mkdir()
    with Image.open(source_images["train"]) as image:
        original_pixels = np.asarray(image)
    generated = {
        "same": original_pixels,
        "shifted": np.roll(original_pixels, shift=8, axis=1),
    }
    for generated_id, pixels in generated.items():
        generated_path = images_dir / f"{generated_id}.png"
        Image.fromarray(pixels).save(generated_path)
        metadata = {
            "source_image_id": "source-train",
            "generated_image_id": generated_id,
            "source_image_path": str(source_images["train"].resolve()),
            "source_sha256": sha256_file(source_images["train"]),
            "generated_image_path": str(generated_path.resolve()),
            "species": "lion",
            "quality_classification": "Accepted",
            "generation_settings": {"resolution": 96, "resize_mode": "stretch"},
        }
        (metadata_dir / f"{generated_id}.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )

    output = tmp_path / "detection"
    summary = prepare_detection_dataset(
        source,
        output,
        synthetic_dir=generated_root,
        preview_limit=0,
    )

    assert summary["included_synthetic_count"] == 1
    geometry_reviews = [
        row
        for row in summary["synthetic_reviews"]
        if row["type"] == "synthetic_geometry_review"
    ]
    assert len(geometry_reviews) == 1
    assert geometry_reviews[0]["generated_image_path"].endswith("shifted.png")
    with (output / "manifest.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    transferred = next(
        row
        for row in rows
        if row["source_kind"] == "synthetic"
    )
    assert transferred["generated_image_id"] == "same"
    assert transferred["geometry_status"] == "geometry_preserved"


def test_manual_synthetic_labels_override_geometry_and_keep_train_only(tmp_path):
    source = tmp_path / "annotated"
    source_images = _yolo_dataset(source)
    generated_root = tmp_path / "synthetic"
    generated_image = generated_root / "images" / "translated.png"
    generated_image.parent.mkdir(parents=True)
    with Image.open(source_images["train"]) as image:
        shifted = np.roll(np.asarray(image), shift=8, axis=1)
    Image.fromarray(shifted).save(generated_image)
    metadata_dir = generated_root / "metadata"
    metadata_dir.mkdir(parents=True)
    metadata = {
        "source_image_id": "source-train",
        "generated_image_id": "generated-1",
        "source_image_path": str(source_images["train"].resolve()),
        "source_sha256": sha256_file(source_images["train"]),
        "generated_image_path": str(generated_image.resolve()),
        "species": "lion",
        "quality_classification": "Manual review required",
        "generation_settings": {"resolution": 96, "resize_mode": "stretch"},
    }
    (metadata_dir / "generated-1.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    leaked_image = generated_root / "images" / "val-descendant.png"
    leaked_image.write_bytes(source_images["val"].read_bytes())
    leaked_metadata = dict(metadata)
    leaked_metadata.update(
        {
            "source_image_id": "source-val",
            "generated_image_id": "generated-val",
            "source_image_path": str(source_images["val"].resolve()),
            "source_sha256": sha256_file(source_images["val"]),
            "generated_image_path": str(leaked_image.resolve()),
            "quality_classification": "Accepted",
        }
    )
    (metadata_dir / "generated-val.json").write_text(
        json.dumps(leaked_metadata), encoding="utf-8"
    )
    manual_labels = tmp_path / "manual"
    manual_labels.mkdir()
    (manual_labels / "translated.txt").write_text(
        "0 0.5 0.5 0.4 0.4\n", encoding="utf-8"
    )

    output = tmp_path / "detection"
    summary = prepare_detection_dataset(
        source,
        output,
        synthetic_dir=generated_root,
        manual_synthetic_labels_dir=manual_labels,
        preview_limit=0,
    )

    assert summary["included_synthetic_count"] == 1
    assert summary["excluded_synthetic_count"] == 1
    assert any(
        review["type"] == "synthetic_test_leakage"
        for review in summary["synthetic_reviews"]
    )
    assert summary["synthetic_images_by_split"] == {
        "train": 1,
        "validation": 0,
        "test": 0,
    }
    with (output / "manifest.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    synthetic = next(row for row in rows if row["source_kind"] == "synthetic")
    assert synthetic["split"] == "train"
    assert synthetic["manual_reviewed"] == "True"
    assert synthetic["geometry_status"] == "manual_corrected"
    assert synthetic["generated_image_id"] == "generated-1"
    assert (output / synthetic["label_path"]).is_file()
