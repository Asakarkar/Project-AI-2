import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image, ImageDraw

from src.experiments.experiment_config import (
    ExperimentConfig,
    ExperimentTrialConfig,
    epochs_for_budget,
    target_synthetic_count,
)
from src.experiments.experiment_runner import ExperimentRunner
from src.experiments.experiment_tracker import paired_bootstrap_comparison
from src.training.yolo_trainer import validate_real_detection_dataset
from scripts.run_experiments import build_experiment_config, build_parser


MANIFEST_FIELDS = (
    "image_path",
    "label_path",
    "split",
    "source_kind",
    "source_image_path",
    "source_image_id",
    "generated_image_id",
    "checksum",
    "source_split",
    "domain",
)


def _create_image_and_label(root: Path, image_relative: str, *, box: bool = True):
    image_path = root / image_relative
    image_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (32, 32), (18, 30, 42))
    ImageDraw.Draw(canvas).rectangle((8, 8, 24, 24), fill=(240, 120, 25))
    canvas.save(image_path)
    label_path = (
        root
        / "labels"
        / Path(image_relative).relative_to("images").with_suffix(".txt")
    )
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text(
        "0 0.5 0.5 0.5 0.5\n" if box else "",
        encoding="utf-8",
    )
    return image_path, label_path


def _make_dataset(root: Path, *, synthetic_count: int = 4) -> Path:
    rows = []
    real_sources = []
    for split, count in (("train", 4), ("val", 2), ("test", 3)):
        for index in range(count):
            image_relative = f"images/{split}/{split}_{index}.png"
            image_path, label_path = _create_image_and_label(root, image_relative)
            source_id = f"{split}-source-{index}"
            domain = (
                "night"
                if split == "test" and index < 2
                else "day"
                if split == "test"
                else "unknown"
            )
            row = {
                "image_path": image_relative,
                "label_path": str(label_path.relative_to(root).as_posix()),
                "split": "validation" if split == "val" else split,
                "source_kind": "real",
                "source_image_path": f"source/{source_id}.jpg",
                "source_image_id": source_id,
                "generated_image_id": "",
                "checksum": f"checksum-{source_id}",
                "source_split": "",
                "domain": domain,
            }
            rows.append(row)
            if split == "train":
                real_sources.append((row, image_path, label_path))

    for index in range(synthetic_count):
        source_row = real_sources[index % len(real_sources)][0]
        image_relative = f"images/train/synthetic_{index}.png"
        _, label_path = _create_image_and_label(root, image_relative)
        rows.append(
            {
                "image_path": image_relative,
                "label_path": label_path.relative_to(root).as_posix(),
                "split": "train",
                "source_kind": "synthetic",
                "source_image_path": source_row["source_image_path"],
                "source_image_id": source_row["source_image_id"],
                "generated_image_id": f"generated-{index}",
                "checksum": source_row["checksum"],
                "source_split": "train",
                "domain": "unknown",
            }
        )

    with (root / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (root / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": ["animal"],
            }
        ),
        encoding="utf-8",
    )
    return root / "data.yaml"


def _config(data_yaml: Path, output: Path, *, ratios=None) -> ExperimentConfig:
    return ExperimentConfig(
        data_yaml=data_yaml,
        output_dir=output,
        trials=ratios
        or (
            ExperimentTrialConfig("real_only", 0.0),
            ExperimentTrialConfig("synthetic_25pct", 0.25),
            ExperimentTrialConfig("synthetic_50pct", 0.5),
            ExperimentTrialConfig("synthetic_100pct", 1.0),
        ),
        model="yolo11n.yaml",
        image_size=64,
        batch_size=1,
        epochs=4,
        workers=0,
        patience=2,
        save_period=1,
        close_mosaic=0,
        amp=False,
        device="cpu",
        seed=7,
        deterministic=True,
        resume=True,
        bootstrap_iterations=100,
    )


def test_synthetic_ratio_counts_and_budget_are_deterministic():
    assert [target_synthetic_count(100, ratio) for ratio in (0, 0.25, 0.5, 1)] == [
        0,
        25,
        50,
        100,
    ]
    assert target_synthetic_count(1, 0.25) == 1
    epochs, steps = epochs_for_budget(
        100,
        100,
        batch_size=10,
        baseline_epochs=10,
        policy="same_optimizer_steps",
    )
    assert epochs == 5
    assert steps == 100


def test_experiment_cli_loads_configured_ratios_and_profile(monkeypatch, tmp_path):
    monkeypatch.delenv("WILDLIFE_EXPERIMENT_DIR", raising=False)
    args = build_parser().parse_args(["--output", str(tmp_path / "reports")])
    config = build_experiment_config(args)
    assert [trial.synthetic_ratio for trial in config.trials] == [
        0.0,
        0.25,
        0.5,
        1.0,
    ]
    assert config.output_dir == (tmp_path / "reports").resolve()
    assert config.model_output_dir is not None
    assert config.model_output_dir.name == "experiments"


def test_mixed_dataset_rejects_synthetic_descendants_of_test_sources(tmp_path):
    data_yaml = _make_dataset(tmp_path / "prepared")
    manifest_path = data_yaml.parent / "manifest.csv"
    with manifest_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    test_source = next(row for row in rows if row["split"] == "test")
    synthetic = next(row for row in rows if row["source_kind"] == "synthetic")
    synthetic["source_image_id"] = test_source["source_image_id"]
    synthetic["source_image_path"] = test_source["source_image_path"]
    with manifest_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="validation/test image"):
        validate_real_detection_dataset(
            data_yaml,
            allow_synthetic_training=True,
        )


def test_paired_bootstrap_compares_identical_images_and_labels_effect():
    baseline = [
        {"image_id": "a", "f1": 0.1},
        {"image_id": "b", "f1": 0.2},
        {"image_id": "c", "f1": 0.1},
    ]
    improved = [
        {"image_id": "a", "f1": 0.5},
        {"image_id": "b", "f1": 0.6},
        {"image_id": "c", "f1": 0.5},
    ]
    comparison = paired_bootstrap_comparison(
        baseline,
        improved,
        metrics=("f1",),
        iterations=200,
        seed=3,
    )
    f1 = comparison["metrics"]["f1"]
    assert f1["mean_difference"] == pytest.approx(0.4)
    assert f1["confidence_interval"]["lower"] > 0
    assert f1["effect"] == "improved"
    with pytest.raises(ValueError, match="same held-out image IDs"):
        paired_bootstrap_comparison(
            baseline,
            improved[:-1],
            iterations=10,
        )


def test_runner_uses_fixed_real_splits_nested_synthetic_samples_and_reports(tmp_path):
    data_yaml = _make_dataset(tmp_path / "prepared")
    captured_training_rows = {}

    class FakeTrainer:
        def __init__(self, options):
            self.options = options

        def train(self):
            details = validate_real_detection_dataset(
                self.options.data_yaml,
                allow_synthetic_training=True,
                night_only_test=True,
            )
            with (self.options.data_yaml.parent / "manifest.csv").open(
                encoding="utf-8",
                newline="",
            ) as file:
                rows = list(csv.DictReader(file))
            captured_training_rows[self.options.run_name] = [
                row["generated_image_id"]
                for row in rows
                if row["source_kind"] == "synthetic"
            ]
            assert details["images_by_split"] == {
                "train": 4 + len(captured_training_rows[self.options.run_name]),
                "validation": 2,
                "test": 2,
            }
            assert self.options.allow_synthetic_training
            assert self.options.night_only_test
            weights = (
                self.options.project_dir
                / self.options.run_name
                / "weights"
            )
            weights.mkdir(parents=True, exist_ok=True)
            (weights / "best.pt").write_bytes(b"fixture")
            (weights / "last.pt").write_bytes(b"fixture")
            metrics = 0.2 + 0.1 * len(captured_training_rows[self.options.run_name])
            report = {
                "precision": metrics,
                "recall": metrics,
                "f1": metrics,
                "map50": metrics,
                "map50_95": metrics / 2,
                "per_class": [
                    {
                        "class_id": 0,
                        "class_name": "animal",
                        "precision": metrics,
                        "recall": metrics,
                        "f1": metrics,
                        "map50": metrics,
                        "map50_95": metrics / 2,
                    }
                ],
                "training": {"device": "cpu"},
                "checkpoints": {
                    "best": str(weights / "best.pt"),
                    "last": str(weights / "last.pt"),
                },
            }
            self.options.report_path.parent.mkdir(parents=True, exist_ok=True)
            self.options.report_path.write_text(
                json.dumps(report),
                encoding="utf-8",
            )
            return report

    class FakePredictor:
        def __init__(self, model):
            self.model = model

        def predict(self, checkpoint, images, **kwargs):
            trial_name = Path(checkpoint).parents[1].name
            for image in images:
                detections = (
                    []
                    if trial_name == "real_only"
                    else [
                        {
                            "x1": 8,
                            "y1": 8,
                            "x2": 24,
                            "y2": 24,
                            "confidence": 0.9,
                            "class_id": 0,
                        }
                    ]
                )
                yield {"image_path": str(image), "detections": detections}

    runner = ExperimentRunner(
        _config(data_yaml, tmp_path / "reports" / "experiments"),
        trainer_factory=FakeTrainer,
        adapter_factory=FakePredictor,
    )
    plan = runner.dry_run()
    assert [item["synthetic_count"] for item in plan["trials"]] == [0, 1, 2, 4]
    assert plan["fixed_partitions"]["real_night_test_count"] == 2

    results = runner.run()
    assert [item["synthetic_count"] for item in results] == [0, 1, 2, 4]
    assert len(captured_training_rows["real_only"]) == 0
    assert set(captured_training_rows["synthetic_25pct"]).issubset(
        captured_training_rows["synthetic_50pct"]
    )
    assert set(captured_training_rows["synthetic_50pct"]).issubset(
        captured_training_rows["synthetic_100pct"]
    )
    assert all(item["night_time"]["test_count"] == 2 for item in results)
    output = tmp_path / "reports" / "experiments"
    assert (output / "experiment_results.csv").is_file()
    assert (output / "experiment_comparison.json").is_file()
    assert (output / "performance_comparison.png").is_file()
    comparison = json.loads(
        (output / "experiment_comparison.json").read_text(encoding="utf-8")
    )
    assert (
        comparison["comparisons_vs_real_only"]["synthetic_25pct"]["metrics"]["f1"][
            "effect"
        ]
        == "improved"
    )


def test_runner_requires_night_domain_and_enough_eligible_synthetic_images(tmp_path):
    data_yaml = _make_dataset(tmp_path / "prepared", synthetic_count=0)
    config = _config(
        data_yaml,
        tmp_path / "output",
        ratios=(
            ExperimentTrialConfig("real_only", 0),
            ExperimentTrialConfig("synthetic_100pct", 1),
        ),
    )
    runner = ExperimentRunner(config)
    with pytest.raises(ValueError, match="eligible synthetic training images"):
        runner.dry_run()
