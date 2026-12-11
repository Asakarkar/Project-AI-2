import csv
import io
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from src.data.archive_handler import ArchiveError, extract_archive, inspect_archive
from src.data.dataset_detector import detect_dataset
from src.data.dataset_inspector import inspect_dataset
from src.data.dataset_statistics import generate_statistics
from src.data.dataset_validator import validate_dataset
from src.data.fixture_generator import generate_artificial_fixtures


def _write_image(path: Path, color=(30, 120, 180)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), color).save(path)


def _image_bytes() -> bytes:
    image = Image.new("RGB", (32, 24), "navy")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_archive_inspect_extract_and_reuse(tmp_path):
    archive_path = tmp_path / "supplied.zip"
    payload = _image_bytes()
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("arbitrary/tree/animal.png", payload)
        archive.writestr("arbitrary/tree/metadata.csv", "image_path,species\n")

    info = inspect_archive(archive_path)
    assert info.file_count == 2
    assert info.image_count == 1
    assert info.total_uncompressed_bytes > 0

    progress = []
    output = tmp_path / "custom-extract"
    extracted = extract_archive(
        archive_path,
        output,
        progress=lambda current, total, name: progress.append((current, total, name)),
    )
    assert extracted == output.resolve()
    assert (output / "arbitrary" / "tree" / "animal.png").read_bytes() == payload
    assert len(progress) == 2
    assert extract_archive(archive_path, output) == output.resolve()
    assert archive_path.is_file()


def test_corrupt_zip_rejected(tmp_path):
    path = tmp_path / "bad.zip"
    path.write_bytes(b"not a zip archive")

    with pytest.raises(ArchiveError, match="valid ZIP"):
        inspect_archive(path)


def test_zip_member_crc_corruption_is_detected(tmp_path):
    path = tmp_path / "crc-corrupt.zip"
    payload = b"unique-payload-for-crc-check"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("payload.bin", payload)
    contents = bytearray(path.read_bytes())
    offset = contents.index(payload)
    contents[offset] ^= 0x01
    path.write_bytes(contents)

    with pytest.raises(ArchiveError, match="Corrupted ZIP member"):
        inspect_archive(path)


@pytest.mark.parametrize("member", ["../escape.txt", "C:/escape.txt", r"..\\escape.txt"])
def test_unsafe_zip_member_rejected_without_writing_outside(tmp_path, member):
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(member, "must not escape")

    with pytest.raises(ArchiveError, match="Unsafe archive member"):
        extract_archive(archive_path, tmp_path / "out")
    assert not (tmp_path.parent / "escape.txt").exists()


def test_species_and_day_night_folder_detection(tmp_path):
    _write_image(tmp_path / "dataset" / "train" / "elephant" / "one.png")
    _write_image(tmp_path / "dataset" / "train" / "giraffe" / "two.png")
    _write_image(tmp_path / "dataset" / "night" / "three.png")

    structure = detect_dataset(tmp_path / "dataset")
    assert structure.dataset_format == "classification_species"
    assert set(structure.species_labels) == {"elephant", "giraffe"}
    assert structure.domain_labels == ["night"]
    assert structure.splits == ["train"]

    domain_root = tmp_path / "domains"
    _write_image(domain_root / "day" / "a.png")
    _write_image(domain_root / "night" / "b.png")
    domain_structure = detect_dataset(domain_root)
    assert domain_structure.dataset_format == "classification_domain"
    assert domain_structure.domain_labels == ["day", "night"]


def test_yolo_and_coco_structure_detection(tmp_path):
    yolo_root = tmp_path / "yolo"
    _write_image(yolo_root / "images" / "train" / "a.jpg")
    (yolo_root / "labels" / "train").mkdir(parents=True)
    (yolo_root / "labels" / "train" / "a.txt").write_text(
        "0 0.5 0.5 0.5 0.5\n", encoding="utf-8"
    )
    (yolo_root / "data.yaml").write_text("names: [animal]\n", encoding="utf-8")
    yolo = detect_dataset(yolo_root)
    assert yolo.dataset_format == "yolo_detection"
    assert yolo.annotation_format == "yolo"

    coco_root = tmp_path / "coco"
    _write_image(coco_root / "images" / "c1.jpg")
    (coco_root / "annotations").mkdir(parents=True)
    document = {
        "images": [{"id": 1, "file_name": "images/c1.jpg", "width": 32, "height": 24}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 4, "bbox": [1, 2, 10, 8]}
        ],
        "categories": [{"id": 4, "name": "antelope"}],
    }
    (coco_root / "annotations" / "instances.json").write_text(
        json.dumps(document), encoding="utf-8"
    )
    coco = detect_dataset(coco_root)
    assert coco.dataset_format == "coco_detection"
    assert coco.species_labels == ["antelope"]
    coco_metadata = inspect_dataset(coco_root)["metadata"]["annotation_records"]
    assert coco_metadata["images/c1.jpg"][0]["annotation_id"] == 1
    assert coco_metadata["images/c1.jpg"][0]["image_id"] == 1


def test_coco_camera_traps_metadata_is_optional_and_conservative(tmp_path):
    root = tmp_path / "camera-traps"
    _write_image(root / "images" / "frame.png")
    document = {
        "images": [
            {
                "id": 1,
                "file_name": "images/frame.png",
                "width": 32,
                "height": 24,
                "camera_id": "camera-12",
                "datetime": "2024-01-02T03:04:05Z",
            }
        ],
        "annotations": [],
        "categories": [],
    }
    (root / "cameras.json").write_text(json.dumps(document), encoding="utf-8")

    record = inspect_dataset(root)["records"][0]
    assert record["camera_id"] == "camera-12"
    assert record["capture_timestamp"] == "2024-01-02T03:04:05Z"
    assert record["domain"] == "unknown"


def test_inspection_metadata_stats_and_canonical_manifest(tmp_path):
    root = tmp_path / "images"
    _write_image(root / "day" / "lion" / "a.png")
    _write_image(root / "day" / "lion" / "duplicate.png")
    (root / "day" / "lion" / "duplicate.png").write_bytes(
        (root / "day" / "lion" / "a.png").read_bytes()
    )
    (root / "metadata.csv").write_text(
        "image_path,species,domain,camera_id\n"
        "day/lion/a.png,lion,day,camera-1\n"
        "missing.png,elephant,night,camera-2\n",
        encoding="utf-8",
    )

    inspection = inspect_dataset(root, checksum=True)
    assert len(inspection["records"]) == 2
    assert inspection["records"][0]["image_width"] == 32
    assert inspection["records"][0]["domain"] == "day"
    assert len(inspection["duplicates"]) == 1
    assert inspection["missing_metadata_images"] == ["missing.png"]

    validation = validate_dataset(inspection)
    assert any(error["type"] == "missing_image" for error in validation["errors"])

    report_dir = tmp_path / "reports"
    manifest = tmp_path / "data" / "manifests" / "sample_manifest.csv"
    summary = generate_statistics(inspection, validation, report_dir, manifest)
    assert summary["total_image_count"] == 2
    assert (report_dir / "dataset_summary.json").is_file()
    assert (report_dir / "dataset_validation.json").is_file()
    assert (report_dir / "dataset_structure.json").is_file()
    assert (report_dir / "species_distribution.csv").is_file()
    assert (report_dir / "domain_distribution.csv").is_file()
    assert (report_dir / "dataset_distribution_chart.png").is_file()
    assert (report_dir / "image_quality_report.csv").is_file()
    assert (report_dir / "image_preview_grid.png").is_file()
    with manifest.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == [
            "image_path",
            "image_filename",
            "species",
            "domain",
            "image_width",
            "image_height",
            "file_size",
            "annotation_path",
            "annotation_format",
            "dataset_split",
            "source_dataset",
            "checksum",
            "capture_timestamp",
            "camera_id",
            "capture_sequence",
            "location_id",
            "group_id",
        ]
        assert len(list(reader)) == 2


def test_corrupt_images_unsupported_formats_and_empty_dirs(tmp_path):
    root = tmp_path / "mixed"
    root.mkdir()
    (root / "broken.jpg").write_bytes(b"not an image")
    (root / "not-supported.gif").write_bytes(b"GIF89a")
    inspection = inspect_dataset(root)
    assert len(inspection["records"]) == 1
    assert inspection["records"][0]["is_valid"] is False
    assert validate_dataset(inspection)["corrupted_image_count"] == 1

    empty = tmp_path / "empty"
    empty.mkdir()
    assert detect_dataset(empty).dataset_format == "unknown"
    assert inspect_dataset(empty)["records"] == []

    unsupported = tmp_path / "unsupported"
    (unsupported / "species").mkdir(parents=True)
    (unsupported / "species" / "sample.gif").write_bytes(b"GIF89a")
    assert detect_dataset(unsupported).dataset_format == "unknown"


def test_supported_image_extensions_are_inspected(tmp_path):
    root = tmp_path / "formats"
    for extension in (".jpg", ".jpeg", ".png", ".webp"):
        _write_image(root / f"image{extension}")

    inspection = inspect_dataset(root)
    assert len(inspection["records"]) == 4
    assert all(record["is_valid"] for record in inspection["records"])


def test_classification_missing_annotations_are_not_errors(tmp_path):
    root = tmp_path / "classification"
    _write_image(root / "lion" / "a.jpg")
    _write_image(root / "zebra" / "b.jpg")

    result = validate_dataset(inspect_dataset(root))
    assert result["dataset_format"] == "classification_species"
    assert result["missing_annotation_count"] == 0
    assert not any(error["type"] == "missing_annotation" for error in result["errors"])


def test_invalid_coco_and_yolo_annotations_are_reported(tmp_path):
    coco_root = tmp_path / "invalid-coco"
    _write_image(coco_root / "images" / "one.png")
    (coco_root / "annotations").mkdir(parents=True)
    (coco_root / "annotations" / "instances.json").write_text(
        '{"images": "wrong schema"}', encoding="utf-8"
    )
    coco_result = validate_dataset(inspect_dataset(coco_root))
    assert any(error["type"] == "metadata_parse_error" for error in coco_result["errors"])

    yolo_root = tmp_path / "invalid-yolo"
    _write_image(yolo_root / "images" / "train" / "one.png")
    labels = yolo_root / "labels" / "train"
    labels.mkdir(parents=True)
    (labels / "one.txt").write_text(
        "8 1.5 0.5 -0.1 0.3\nnot a label\n", encoding="utf-8"
    )
    (yolo_root / "data.yaml").write_text("names: [animal]\n", encoding="utf-8")
    yolo_result = validate_dataset(inspect_dataset(yolo_root))
    error_types = {error["type"] for error in yolo_result["errors"]}
    assert "invalid_class_id" in error_types
    assert "invalid_bounding_box" in error_types
    assert "invalid_yolo_label" in error_types


def test_missing_yolo_annotations_are_reported_as_warnings(tmp_path):
    root = tmp_path / "missing-yolo-label"
    _write_image(root / "images" / "train" / "one.png")
    _write_image(root / "images" / "train" / "two.png")
    (root / "labels" / "train").mkdir(parents=True)
    (root / "labels" / "train" / "one.txt").write_text("", encoding="utf-8")
    (root / "data.yaml").write_text("train: images/train\nnames: [animal]\n", encoding="utf-8")

    validation = validate_dataset(inspect_dataset(root))
    assert validation["dataset_format"] == "yolo_detection"
    assert validation["missing_annotation_count"] == 1
    assert any(
        warning["type"] == "missing_annotation"
        for warning in validation["warnings"]
    )
    assert any(warning["type"] == "empty_label" for warning in validation["warnings"])


def test_metadata_annotation_reference_must_exist_inside_dataset(tmp_path):
    root = tmp_path / "annotation-reference"
    _write_image(root / "animal.png")
    (root / "metadata.csv").write_text(
        "image_path,annotation_path\nanimal.png,../outside.txt\n",
        encoding="utf-8",
    )

    validation = validate_dataset(inspect_dataset(root))
    assert any(
        error["type"] == "invalid_annotation_reference"
        for error in validation["errors"]
    )


def test_fixture_generator_marks_non_research_images(tmp_path):
    fixture_dir = generate_artificial_fixtures(tmp_path / "fixtures", image_count=2)
    assert len(list(fixture_dir.glob("*.png"))) == 2
    assert "must never be used as research evidence" in (
        fixture_dir / "NOT_SCIENTIFIC_DATA.txt"
    ).read_text(encoding="utf-8")
