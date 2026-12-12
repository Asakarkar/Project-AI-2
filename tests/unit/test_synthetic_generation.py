import csv
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from scripts.generate_synthetic import (
    _read_source_metadata,
    build_parser as build_generate_parser,
    main as generate_synthetic_main,
    run as generate_synthetic_run,
)
from src.generation.batch_generator import BatchImageGenerator
from src.generation.condition_manager import ConditionManager
from src.generation.image_generator import ImageGenerator
from src.models.generator import ResNetGenerator
from src.cli import main as project_cli_main


@pytest.fixture
def trained_generator_checkpoint(tmp_path):
    torch.manual_seed(23)
    generator = ResNetGenerator(
        input_channels=3,
        output_channels=3,
        base_filters=4,
        residual_blocks=1,
    )
    path = tmp_path / "trained-cycle.pt"
    torch.save(
        {
            "model": {
                f"G_A2B.{name}": value
                for name, value in generator.state_dict().items()
            },
            "epoch": 1,
        },
        path,
    )
    return path


def _generator(checkpoint_path):
    return ImageGenerator.from_checkpoint(
        checkpoint_path,
        model_config={"generator_filters": 4, "residual_blocks": 1},
        resolution=32,
        device="cpu",
    )


def _simulation_fixture(tmp_path, *, train_count=3, approve_held_out=False):
    raw_root = tmp_path / "raw"
    source_dir = raw_root / "ena24"
    detection_root = tmp_path / "ena24_detection"
    coco_images = []
    coco_annotations = []
    rows = []
    approvals = []
    split_rows = [("train", index) for index in range(train_count)]
    if approve_held_out:
        split_rows.extend((("validation", train_count), ("test", train_count + 1)))

    for split, index in split_rows:
        name = f"frame-{index}.png"
        source = source_dir / name
        source.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 40), (120 + index, 140, 160)).save(source)
        image_bytes = source.read_bytes()
        source_id = f"source-{split}-{index}"
        label_relative = f"labels/{split}/{Path(name).stem}.txt"
        image_relative = f"images/{split}/{name}"
        label_path = detection_root / label_relative
        detection_image_path = detection_root / image_relative
        label_path.parent.mkdir(parents=True, exist_ok=True)
        detection_image_path.parent.mkdir(parents=True, exist_ok=True)
        detection_image_path.write_bytes(image_bytes)
        label_path.write_text("0 0.5 0.5 0.5 0.4\n", encoding="utf-8")
        rows.append(
            {
                "image_path": image_relative,
                "label_path": label_relative,
                "split": split,
                "source_kind": "real",
                "source_image_path": f"ena24/{name}",
                "source_dataset": "raw",
                "domain": "unknown",
                "source_split": "",
                "capture_sequence": "",
                "camera_id": "",
                "location_id": "",
                "group_id": "",
                "checksum": hashlib.sha256(image_bytes).hexdigest(),
                "source_image_id": source_id,
                "generated_image_id": "",
                "source_annotation_format": "coco",
                "source_annotation_path": "ena24.json",
                "manual_annotation_path": "",
                "generation_metadata_path": "",
                "species": '["zebra"]',
                "box_count": 1,
                "geometry_status": "not_applicable",
                "manual_reviewed": False,
            }
        )
        coco_images.append(
            {
                "id": 1000 + index,
                "file_name": name,
                "width": 64,
                "height": 40,
            }
        )
        coco_annotations.append(
            {
                "id": 7000 + index,
                "image_id": 1000 + index,
                "category_id": 17,
                "bbox": [16, 12, 32, 16],
            }
        )
        if split == "train":
            approvals.append(
                {
                    "source_image_id": source_id,
                    "source_image_path": f"ena24/{name}",
                    "approved_daytime": "true",
                    "approved_by": "test-reviewer",
                    "approved_at": "2026-01-01T00:00:00Z",
                    "review_notes": "Fixture daylight approval",
                }
            )
        elif approve_held_out:
            approvals.append(
                {
                    "source_image_id": source_id,
                    "source_image_path": f"ena24/{name}",
                    "approved_daytime": "true",
                    "approved_by": "test-reviewer",
                    "approved_at": "2026-01-01T00:00:00Z",
                    "review_notes": "Must never be selected",
                }
            )

    detection_root.mkdir(parents=True, exist_ok=True)
    (detection_root / "data.yaml").write_text(
        "names:\n- zebra\n", encoding="utf-8"
    )
    manifest_path = detection_root / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    approval_path = tmp_path / "daytime-approvals.csv"
    with approval_path.open("w", encoding="utf-8", newline="") as file:
        fields = (
            "source_image_id",
            "source_image_path",
            "approved_daytime",
            "approved_by",
            "approved_at",
            "review_notes",
        )
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(approvals)

    raw_root.mkdir(parents=True, exist_ok=True)
    coco_path = raw_root / "ena24.json"
    coco_path.write_text(
        json.dumps(
            {
                "images": coco_images,
                "annotations": coco_annotations,
                "categories": [{"id": 17, "name": "zebra"}],
            }
        ),
        encoding="utf-8",
    )
    return {
        "raw_root": raw_root,
        "dataset_root": detection_root,
        "dataset_manifest": manifest_path,
        "approval_manifest": approval_path,
        "coco_json": coco_path,
        "rows": rows,
    }


def _simulation_argv(fixture, output_dir, *, limit=2, intensities=("0.35", "0.55"), seed="42"):
    return [
        "--mode",
        "simulation",
        "--profile",
        "local",
        "--dataset-root",
        str(fixture["dataset_root"]),
        "--dataset-manifest",
        str(fixture["dataset_manifest"]),
        "--raw-root",
        str(fixture["raw_root"]),
        "--coco-json",
        str(fixture["coco_json"]),
        "--approval-manifest",
        str(fixture["approval_manifest"]),
        "--source-limit",
        str(limit),
        "--output-dir",
        str(output_dir),
        "--format",
        "png",
        "--seed",
        seed,
        *[value for intensity in intensities for value in ("--intensity", intensity)],
    ]


def test_load_checkpoint_and_translate_single_image(trained_generator_checkpoint, tmp_path):
    generator = _generator(trained_generator_checkpoint)
    image = Image.new("L", (48, 24), 120)

    translated = generator.translate(image)

    assert translated.size == (32, 32)
    assert translated.mode == "RGB"


def test_directory_generation_records_provenance_and_resumes(
    trained_generator_checkpoint, tmp_path
):
    source_dir = tmp_path / "day-images"
    source_dir.mkdir()
    source_hashes = {}
    for name, color in (
        ("camera_a.jpg", (120, 80, 30)),
        ("camera_b.png", (50, 180, 90)),
        ("nested/camera_c.webp", (210, 140, 50)),
    ):
        source = source_dir / name
        source.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (43, 29), color).save(source)
        source_hashes[name] = source.read_bytes()

    output_dir = tmp_path / "synthetic"
    generator = _generator(trained_generator_checkpoint)
    pipeline = BatchImageGenerator(generator, output_dir, output_format="png")
    first = pipeline.generate(
        source_dir,
        species="zebra",
        conditions=["low_illumination", "rain"],
        condition_settings={"low_illumination": 0.4, "rain": 0.2},
        seed=11,
    )

    assert first["generated_count"] == 3
    assert first["skipped_count"] == 0
    image_paths = list((output_dir / "images").glob("*.png"))
    assert len(image_paths) == 3
    for path in image_paths:
        with Image.open(path) as generated:
            generated.verify()
        with Image.open(path) as generated:
            assert generated.size == (32, 32)
            assert generated.mode == "RGB"

    metadata_paths = list((output_dir / "metadata").glob("*.json"))
    assert len(metadata_paths) == 3
    metadata = [json.loads(path.read_text(encoding="utf-8")) for path in metadata_paths]
    assert len({row["source_image_id"] for row in metadata}) == 3
    assert len({row["generated_image_id"] for row in metadata}) == 3
    assert {row["species"] for row in metadata} == {"zebra"}
    assert all(row["model_checkpoint"] == str(trained_generator_checkpoint.resolve()) for row in metadata)
    assert all(row["validation_status"] == "image_integrity_passed_species_unverified" for row in metadata)
    assert all(row["validation_details"]["species_consistency"] == "not_evaluated" for row in metadata)
    assert all(
        all(
            condition["implementation"] == "simulated_post_generation"
            and condition["learned_conditioning"] is False
            for condition in row["applied_conditions"]
        )
        for row in metadata
    )
    assert {row["source_filename"] for row in metadata} == {
        "camera_a.jpg",
        "camera_b.png",
        "camera_c.webp",
    }

    with (output_dir / "generation_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        manifest_rows = list(csv.DictReader(file))
    assert len(manifest_rows) == 3
    assert all(row["generated_image_id"] for row in manifest_rows)

    second = pipeline.generate(
        source_dir,
        species="zebra",
        conditions=["low_illumination", "rain"],
        condition_settings={"low_illumination": 0.4, "rain": 0.2},
        seed=11,
    )
    assert second["generated_count"] == 0
    assert second["skipped_count"] == 3
    assert {name: (source_dir / name).read_bytes() for name in source_hashes} == source_hashes


def test_single_file_generation_preserves_filename_in_metadata(
    trained_generator_checkpoint, tmp_path
):
    source = tmp_path / "original-day-frame.png"
    Image.new("RGB", (20, 28), "green").save(source)
    output_dir = tmp_path / "single-output"
    pipeline = BatchImageGenerator(_generator(trained_generator_checkpoint), output_dir)

    result = pipeline.generate(source, species="lion")

    assert result["generated_count"] == 1
    metadata_path = next((output_dir / "metadata").glob("*.json"))
    record = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert record["source_filename"] == source.name
    assert record["source_image_path"] == str(source.resolve())
    assert Path(record["generated_image_path"]).is_file()


def test_source_manifest_metadata_preserves_original_annotation_lineage(
    trained_generator_checkpoint, tmp_path
):
    source = tmp_path / "prepared" / "trainA" / "translated-input.png"
    source.parent.mkdir(parents=True)
    Image.new("RGB", (32, 32), "olive").save(source)
    original = tmp_path / "original" / "zebra.png"
    original.parent.mkdir()
    Image.new("RGB", (64, 48), "tan").save(original)
    original_checksum = hashlib.sha256(original.read_bytes()).hexdigest()
    metadata = {
        "source_image_id": "stable-annotation-source-id",
        "source_image_absolute_path": str(original.resolve()),
        "source_dataset_root": str(original.parent.parent.resolve()),
        "image_path": "day/zebra.png",
        "checksum": original_checksum,
        "species": "zebra",
        "domain": "day",
        "dataset_split": "train",
    }

    output = tmp_path / "synthetic"
    result = BatchImageGenerator(
        _generator(trained_generator_checkpoint),
        output,
        output_format="png",
    ).generate(
        source.parent,
        source_metadata_by_path={str(source.resolve()): metadata},
    )

    assert result["generated_count"] == 1
    record = json.loads(next((output / "metadata").glob("*.json")).read_text())
    assert record["source_image_id"] == "stable-annotation-source-id"
    assert record["source_image_path"] == str(original.resolve())
    assert record["source_sha256"] == original_checksum
    assert record["source_relative_path"] == "day/zebra.png"
    assert record["species"] == "zebra"
    assert record["domain"] == "day"
    assert record["source_dataset_split"] == "train"


def test_source_manifest_maps_only_safe_training_day_images(tmp_path):
    cycle_root = tmp_path / "cyclegan"
    train_image = cycle_root / "trainA" / "frame.png"
    validation_image = cycle_root / "valA" / "held-out.png"
    original_root = tmp_path / "wildlife"
    original = original_root / "day" / "frame.png"
    for path in (train_image, validation_image, original):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), "white").save(path)
    manifest_path = cycle_root / "species_manifest.csv"
    fields = (
        "cyclegan_image_path",
        "dataset_split",
        "domain",
        "source_image_absolute_path",
        "source_dataset_root",
        "source_image_id",
        "checksum",
        "image_path",
        "species",
    )
    with manifest_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "cyclegan_image_path": "trainA/frame.png",
                "dataset_split": "train",
                "domain": "day",
                "source_image_absolute_path": str(original),
                "source_dataset_root": str(original_root),
                "source_image_id": "train-source",
                "checksum": "a" * 64,
                "image_path": "day/frame.png",
                "species": "zebra",
            }
        )
        writer.writerow(
            {
                "cyclegan_image_path": "valA/held-out.png",
                "dataset_split": "validation",
                "domain": "day",
                "source_image_absolute_path": str(original),
                "source_dataset_root": str(original_root),
                "source_image_id": "held-out-source",
                "checksum": "b" * 64,
                "image_path": "day/held-out.png",
                "species": "zebra",
            }
        )

    metadata = _read_source_metadata(manifest_path)

    assert set(metadata) == {str(train_image.resolve())}
    assert metadata[str(train_image.resolve())]["source_image_id"] == "train-source"


def test_condition_manager_rejects_bad_intensities_and_is_seeded():
    manager = ConditionManager()
    image = Image.new("RGB", (32, 32), (120, 140, 160))

    first, applied = manager.apply(image, ["rain"], settings={"rain": 0.8}, seed=17)
    second, _ = manager.apply(image, ["rain"], settings={"rain": 0.8}, seed=17)
    assert first.tobytes() == second.tobytes()
    assert applied[0]["learned_conditioning"] is False
    with pytest.raises(ValueError, match="between 0 and 1"):
        manager.apply(image, ["fog"], settings={"fog": 1.5})
    with pytest.raises(ValueError, match="Unsupported"):
        manager.apply(image, ["animal_preservation"])


def test_invalid_checkpoint_and_output_inside_input_are_reported(
    trained_generator_checkpoint, tmp_path
):
    bad_checkpoint = tmp_path / "bad.pt"
    bad_checkpoint.write_text("not a checkpoint", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot load CycleGAN checkpoint"):
        ImageGenerator.from_checkpoint(bad_checkpoint, device="cpu")

    source_dir = tmp_path / "input"
    source_dir.mkdir()
    Image.new("RGB", (32, 32), "white").save(source_dir / "frame.png")
    pipeline = BatchImageGenerator(
        _generator(trained_generator_checkpoint),
        source_dir / "synthetic",
    )
    with pytest.raises(ValueError, match="outside the input directory"):
        pipeline.generate(source_dir)


def test_continue_on_error_keeps_successful_generation_manifest(
    trained_generator_checkpoint, tmp_path
):
    source_dir = tmp_path / "mixed-input"
    source_dir.mkdir()
    Image.new("RGB", (24, 24), "white").save(source_dir / "valid.png")
    (source_dir / "broken.jpg").write_bytes(b"not an image")
    output_dir = tmp_path / "partial-output"
    pipeline = BatchImageGenerator(_generator(trained_generator_checkpoint), output_dir)

    result = pipeline.generate(source_dir, continue_on_error=True)

    assert result["generated_count"] == 1
    assert result["failed_count"] == 1
    with (output_dir / "generation_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1


def test_generation_cli_help():
    with pytest.raises(SystemExit) as exit_info:
        generate_synthetic_main(["--help"])
    assert exit_info.value.code == 0


def test_generation_cli_end_to_end_with_artificial_input(
    trained_generator_checkpoint, tmp_path
):
    source = tmp_path / "source.png"
    Image.new("RGB", (37, 25), (130, 90, 45)).save(source)
    model_config = tmp_path / "model.yaml"
    model_config.write_text(
        "model:\n  generator_filters: 4\n  residual_blocks: 1\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "cli-output"

    exit_code = generate_synthetic_main(
        [
            str(source),
            "--checkpoint",
            str(trained_generator_checkpoint),
            "--model-config",
            str(model_config),
            "--profile",
            "local",
            "--output-dir",
            str(output_dir),
            "--resolution",
            "32",
            "--device",
            "cpu",
            "--species",
            "elephant",
        ]
    )

    assert exit_code == 0
    assert len(list((output_dir / "images").iterdir())) == 1
    record = json.loads(next((output_dir / "metadata").glob("*.json")).read_text())
    assert record["species"] == "elephant"


def test_simulation_mode_without_checkpoint_preserves_dimensions_and_lineage(
    tmp_path, monkeypatch
):
    fixture = _simulation_fixture(tmp_path)
    original_bytes = {
        path: path.read_bytes()
        for path in (fixture["raw_root"] / "ena24").glob("*.png")
    }

    def fail_if_checkpoint_loaded(*args, **kwargs):
        raise AssertionError("Simulation mode must not load a CycleGAN checkpoint.")

    monkeypatch.setattr(ImageGenerator, "from_checkpoint", fail_if_checkpoint_loaded)
    output_dir = tmp_path / "synthetic" / "ena24_lowlight_sim_v1"

    assert generate_synthetic_main(_simulation_argv(fixture, output_dir)) == 0

    image_paths = sorted((output_dir / "images").glob("*.png"))
    metadata_paths = sorted((output_dir / "metadata").glob("*.json"))
    assert len(image_paths) == len(metadata_paths) == 4
    metadata = [
        json.loads(path.read_text(encoding="utf-8")) for path in metadata_paths
    ]
    assert {row["source_dataset_split"] for row in metadata} == {"train"}
    assert {row["model_type"] for row in metadata} == {"pixel_simulation"}
    assert {row["source_checkpoint"] for row in metadata} == {None}
    assert {row["transformation_method"] for row in metadata} == {
        "simulated_low_light"
    }
    assert {row["annotation_review_status"] for row in metadata} == {"pending"}
    assert {row["annotation_transfer_status"] for row in metadata} == {
        "pending_visual_review"
    }
    assert all(row["annotation_human_verified"] is False for row in metadata)
    assert all(row["geometry_preserved"] is True for row in metadata)
    assert {
        row["generation_settings"]["condition_settings"]["low_illumination"]
        for row in metadata
    } == {0.35, 0.55}
    for row in metadata:
        generated = Path(row["generated_image_path"])
        with Image.open(generated) as image:
            assert image.size == (64, 40)
        assert row["source_dimensions"] == row["generated_dimensions"] == [64, 40]
        assert row["original_coco_image_id"] in {1000, 1001, 1002}
        assert len(row["original_coco_annotation_ids"]) == 1
        assert row["source_annotations"][0]["source_annotation_id"] in {
            7000,
            7001,
            7002,
        }
        assert row["source_annotations"][0]["source_class_id"] == 17
        assert row["source_annotations"][0]["yolo_class_id"] == 0
        assert row["source_annotations"][0]["bbox_xyxy"] == [
            16.0,
            12.0,
            48.0,
            28.0,
        ]
        assert row["generated_sha256"] == hashlib.sha256(
            generated.read_bytes()
        ).hexdigest()
        assert row["source_sha256"] == hashlib.sha256(
            Path(row["source_image_path"]).read_bytes()
        ).hexdigest()
        assert row["daytime_source_approval"]["manually_approved"] is True
    assert {
        path: path.read_bytes() for path in original_bytes
    } == original_bytes
    selection = json.loads(
        (output_dir / "reports" / "source_selection.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(selection["selected_sources"]) == 2
    assert {row["dataset_split"] for row in selection["selected_sources"]} == {
        "train"
    }
    with (output_dir / "generation_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        manifest_rows = list(csv.DictReader(file))
    assert len(manifest_rows) == 4
    assert json.loads(manifest_rows[0]["original_coco_annotation_ids"])


def test_simulation_resolves_exact_coco_paths_with_duplicate_basenames(tmp_path):
    fixture = _simulation_fixture(tmp_path, train_count=3)
    document = json.loads(fixture["coco_json"].read_text(encoding="utf-8"))
    for image in document["images"]:
        image["file_name"] = f"ena24/{image['file_name']}"
    document["images"].append(
        {
            "id": 9000,
            "file_name": "other/frame-0.png",
            "width": 64,
            "height": 40,
        }
    )
    fixture["coco_json"].write_text(json.dumps(document), encoding="utf-8")
    output_dir = tmp_path / "exact-path-output"

    assert generate_synthetic_main(
        _simulation_argv(fixture, output_dir, limit=3, intensities=("0.35",))
    ) == 0

    metadata = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (output_dir / "metadata").glob("*.json")
    ]
    assert len(metadata) == 3
    assert {
        row["original_coco_image_id"] for row in metadata
    } == {1000, 1001, 1002}
    assert all(row["coco_lineage_available"] is True for row in metadata)


def test_simulation_rejects_ambiguous_coco_basename(tmp_path, caplog):
    fixture = _simulation_fixture(tmp_path, train_count=3)
    document = json.loads(fixture["coco_json"].read_text(encoding="utf-8"))
    document["images"].append(
        {
            "id": 9000,
            "file_name": "other/frame-0.png",
            "width": 64,
            "height": 40,
        }
    )
    fixture["coco_json"].write_text(json.dumps(document), encoding="utf-8")
    output_dir = tmp_path / "ambiguous-output"

    assert generate_synthetic_main(
        _simulation_argv(fixture, output_dir, limit=3, intensities=("0.35",))
    ) == 2

    assert "Ambiguous COCO basename" in caplog.text
    assert not output_dir.exists()


def test_simulation_uses_label_lineage_when_coco_image_is_missing(tmp_path):
    fixture = _simulation_fixture(tmp_path, train_count=3)
    document = json.loads(fixture["coco_json"].read_text(encoding="utf-8"))
    document["images"] = [
        image for image in document["images"] if image["id"] != 1001
    ]
    fixture["coco_json"].write_text(json.dumps(document), encoding="utf-8")
    output_dir = tmp_path / "label-lineage-output"

    assert generate_synthetic_main(
        _simulation_argv(fixture, output_dir, limit=3, intensities=("0.35",))
    ) == 0

    metadata = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (output_dir / "metadata").glob("*.json")
    ]
    missing_coco = next(
        row for row in metadata if row["source_image_id"] == "source-train-1"
    )
    assert missing_coco["coco_lineage_available"] is False
    assert missing_coco["original_coco_image_id"] is None
    assert missing_coco["original_coco_annotation_ids"] == []
    assert missing_coco["source_annotations"] == [
        {
            "source_annotation_id": None,
            "class_name": "zebra",
            "source_class_id": None,
            "yolo_class_id": 0,
            "source_bbox_xywh": None,
            "bbox_xyxy": [16.0, 12.0, 48.0, 28.0],
        }
    ]
    assert len(missing_coco["source_sha256"]) == 64


def test_low_illumination_condition_keeps_size_and_existing_formula():
    image = Image.new("RGB", (11, 7), (120, 140, 160))

    transformed, applied = ConditionManager().apply(
        image,
        ["low_illumination"],
        settings={"low_illumination": 0.35},
        seed=42,
    )

    assert transformed.size == image.size
    assert transformed.getpixel((0, 0)) == (84, 98, 112)
    assert applied[0]["intensity"] == 0.35
    assert applied[0]["seed"] == 42
    assert applied[0]["learned_conditioning"] is False


def test_simulation_selection_and_outputs_are_reproducible(tmp_path):
    fixture = _simulation_fixture(tmp_path, train_count=4)
    first_output = tmp_path / "first-simulation"
    second_output = tmp_path / "second-simulation"

    assert generate_synthetic_main(
        _simulation_argv(fixture, first_output, limit=2, intensities=("0.35",))
    ) == 0
    assert generate_synthetic_main(
        _simulation_argv(fixture, second_output, limit=2, intensities=("0.35",))
    ) == 0

    first_selection = json.loads(
        (first_output / "reports" / "source_selection.json").read_text()
    )
    second_selection = json.loads(
        (second_output / "reports" / "source_selection.json").read_text()
    )
    assert [
        row["source_image_id"] for row in first_selection["selected_sources"]
    ] == [
        row["source_image_id"] for row in second_selection["selected_sources"]
    ]
    first_images = sorted((first_output / "images").glob("*.png"))
    second_images = sorted((second_output / "images").glob("*.png"))
    assert [path.name for path in first_images] == [path.name for path in second_images]
    assert [path.read_bytes() for path in first_images] == [
        path.read_bytes() for path in second_images
    ]


def test_simulation_rejects_held_out_sources_before_writing(tmp_path):
    fixture = _simulation_fixture(tmp_path, approve_held_out=True)
    heldout_approval = tmp_path / "heldout-approval.csv"
    with heldout_approval.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "source_image_id",
                "source_image_path",
                "approved_daytime",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "source_image_id": "source-validation-3",
                "source_image_path": "ena24/frame-3.png",
                "approved_daytime": "true",
            }
        )
    fixture["approval_manifest"] = heldout_approval
    output_dir = tmp_path / "heldout-output"

    with pytest.raises(ValueError, match="not a real training image"):
        generate_synthetic_run(
            build_generate_parser().parse_args(
                _simulation_argv(fixture, output_dir, limit=1)
            )
        )
    assert not output_dir.exists()


@pytest.mark.parametrize("missing", ["image", "label"])
def test_simulation_fails_before_output_for_missing_inputs(tmp_path, missing):
    fixture = _simulation_fixture(tmp_path, train_count=1)
    row = fixture["rows"][0]
    path = (
        fixture["raw_root"] / row["source_image_path"]
        if missing == "image"
        else fixture["dataset_root"] / row["label_path"]
    )
    path.unlink()
    output_dir = tmp_path / f"missing-{missing}-output"

    result = generate_synthetic_main(
        _simulation_argv(fixture, output_dir, limit=1, intensities=("0.35",))
    )

    assert result == 2
    assert not output_dir.exists()


def test_simulation_refuses_existing_output_directory(tmp_path):
    fixture = _simulation_fixture(tmp_path, train_count=1)
    output_dir = tmp_path / "existing-output"
    output_dir.mkdir()
    sentinel = output_dir / "keep.txt"
    sentinel.write_text("existing experiment", encoding="utf-8")

    result = generate_synthetic_main(
        _simulation_argv(fixture, output_dir, limit=1, intensities=("0.35",))
    )

    assert result == 2
    assert sentinel.read_text(encoding="utf-8") == "existing experiment"


def test_main_cli_builds_simulation_command_without_checkpoint(tmp_path, capsys):
    fixture = _simulation_fixture(tmp_path, train_count=1)
    output_dir = tmp_path / "cli-output"

    result = project_cli_main(
        [
            "generate",
            "--mode",
            "simulation",
            "--profile",
            "local",
            "--dataset-root",
            str(fixture["dataset_root"]),
            "--raw-root",
            str(fixture["raw_root"]),
            "--approval-manifest",
            str(fixture["approval_manifest"]),
            "--source-limit",
            "1",
            "--intensity",
            "0.35",
            "--output-dir",
            str(output_dir),
            "--dry-run",
        ]
    )

    assert result == 0
    plan = json.loads(capsys.readouterr().out)
    command = plan["command"]
    assert "--mode" in command
    assert "simulation" in command
    assert "--checkpoint" not in command


@pytest.mark.parametrize(
    "effect_name",
    ["gamma_adjustment", "sensor_noise", "spatial_illumination", "vignette"],
)
def test_new_simulation_effects_preserve_size_and_are_seeded(effect_name):
    image = Image.new("RGB", (32, 24), (150, 140, 130))
    manager = ConditionManager()

    first, applied_first = manager.apply(
        image,
        [effect_name],
        settings={effect_name: 0.4},
        seed=99,
    )
    second, _ = manager.apply(
        image,
        [effect_name],
        settings={effect_name: 0.4},
        seed=99,
    )

    assert first.size == image.size
    assert first.tobytes() == second.tobytes()
    assert applied_first[0]["name"] == effect_name
    assert applied_first[0]["intensity"] == 0.4
    assert applied_first[0]["seed"] == 99


def test_simulation_combined_and_independent_cli_effects_preserve_lineage(tmp_path):
    fixture = _simulation_fixture(tmp_path, train_count=2)
    original_bytes = {
        path: path.read_bytes()
        for path in (fixture["raw_root"] / "ena24").glob("*.png")
    }
    gamma_out = tmp_path / "gamma-only"
    combined_out_1 = tmp_path / "combined-1"
    combined_out_2 = tmp_path / "combined-2"

    assert (
        generate_synthetic_main(
            [
                *_simulation_argv(fixture, gamma_out, limit=1, intensities=()),
                "--gamma-intensity",
                "0.5",
            ]
        )
        == 0
    )
    gamma_meta = json.loads(next((gamma_out / "metadata").glob("*.json")).read_text())
    assert gamma_meta["transformation_condition"] == ["gamma_adjustment"]
    assert [c["name"] for c in gamma_meta["applied_conditions"]] == ["gamma_adjustment"]
    assert gamma_meta["applied_conditions"][0]["intensity"] == 0.5
    assert gamma_meta["source_dimensions"] == gamma_meta["generated_dimensions"] == [64, 40]
    assert gamma_meta["source_annotations"][0]["bbox_xyxy"] == [16.0, 12.0, 48.0, 28.0]
    assert gamma_meta["annotation_human_verified"] is False
    assert "luma_stats" in gamma_meta["validation_details"]

    assert (
        generate_synthetic_main(
            [
                *_simulation_argv(fixture, combined_out_1, limit=1, intensities=()),
                "--sim-preset",
                "combined",
            ]
        )
        == 0
    )
    assert (
        generate_synthetic_main(
            [
                *_simulation_argv(fixture, combined_out_2, limit=1, intensities=()),
                "--sim-preset",
                "combined",
            ]
        )
        == 0
    )
    img1 = next((combined_out_1 / "images").glob("*.png")).read_bytes()
    img2 = next((combined_out_2 / "images").glob("*.png")).read_bytes()
    assert img1 == img2
    comb_meta = json.loads(next((combined_out_1 / "metadata").glob("*.json")).read_text())
    assert comb_meta["transformation_condition"] == [
        "low_illumination",
        "gamma_adjustment",
        "sensor_noise",
        "spatial_illumination",
        "vignette",
    ]
    assert len(comb_meta["applied_conditions"]) == 5
    assert {path: path.read_bytes() for path in original_bytes} == original_bytes


def test_simulation_rejects_invalid_effect_intensities_and_flags(tmp_path):
    fixture = _simulation_fixture(tmp_path, train_count=1)
    out1 = tmp_path / "invalid-limit"
    out2 = tmp_path / "invalid-combo"

    # Exceeds low_illumination intensity_limits (0.8) from configs/generation.yaml
    assert (
        generate_synthetic_main(
            _simulation_argv(fixture, out1, limit=1, intensities=("0.95",))
        )
        == 2
    )
    assert not out1.exists()

    # Cannot combine --sim-preset with --gamma-intensity
    assert (
        generate_synthetic_main(
            [
                *_simulation_argv(fixture, out2, limit=1, intensities=()),
                "--sim-preset",
                "combined",
                "--gamma-intensity",
                "0.3",
            ]
        )
        == 2
    )
    assert not out2.exists()

    with pytest.raises(ValueError, match="between 0 and 0.8"):
        ConditionManager(intensity_limits={"low_illumination": 0.8}).apply(
            Image.new("RGB", (16, 16), (100, 100, 100)),
            ["low_illumination"],
            settings={"low_illumination": 0.9},
        )


def test_simulation_excessive_darkness_safeguard_flags_manual_review(tmp_path):
    fixture = _simulation_fixture(tmp_path, train_count=1)
    # Replace source with a very dark image so low-light simulation triggers safeguard
    row = fixture["rows"][0]
    dark_src = fixture["raw_root"] / row["source_image_path"]
    Image.new("RGB", (64, 40), (15, 15, 15)).save(dark_src)
    dark_bytes = dark_src.read_bytes()
    (fixture["dataset_root"] / row["image_path"]).write_bytes(dark_bytes)
    row["checksum"] = hashlib.sha256(dark_bytes).hexdigest()
    with fixture["dataset_manifest"].open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    out_dir = tmp_path / "dark-safeguard"
    assert (
        generate_synthetic_main(
            _simulation_argv(fixture, out_dir, limit=1, intensities=("0.5",))
        )
        == 0
    )
    meta = json.loads(next((out_dir / "metadata").glob("*.json")).read_text())
    assert meta["validation_status"] == "manual_review_excessive_darkness"
    assert meta["validation_details"]["quality_safeguard_flagged"] is True
    assert meta["annotation_review_status"] == "pending"

