import csv
import json
from pathlib import Path

import pytest
import yaml
from PIL import Image, ImageDraw

from src.experiments.experiment_config import (
    ExperimentConfig,
    ExperimentTrialConfig,
)
from src.experiments.experiment_runner import ExperimentRunner


pytest.importorskip("ultralytics")
pytest.importorskip("torch")


def _create_dataset(root: Path) -> Path:
    rows = []
    examples = (
        ("train", "train", "day", 0),
        ("train", "train", "day", 1),
        ("val", "validation", "night", 0),
        ("test", "test", "night", 0),
        ("test", "test", "night", 1),
    )
    for folder, split, domain, index in examples:
        image_relative = f"images/{folder}/{split}_{index}.png"
        image_path = root / image_relative
        image_path.parent.mkdir(parents=True, exist_ok=True)
        canvas = Image.new("RGB", (64, 64), (20, 32, 45))
        ImageDraw.Draw(canvas).rectangle((16, 16, 48, 48), fill=(240, 100, 25))
        canvas.save(image_path)
        label = root / "labels" / folder / f"{split}_{index}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        rows.append(
            {
                "image_path": image_relative,
                "label_path": label.relative_to(root).as_posix(),
                "split": split,
                "source_kind": "real",
                "source_image_path": f"source/{split}_{index}.jpg",
                "source_image_id": f"{split}-{index}",
                "generated_image_id": "",
                "checksum": f"checksum-{split}-{index}",
                "source_split": "",
                "domain": domain,
            }
        )
    with (root / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    data_yaml = root / "data.yaml"
    data_yaml.write_text(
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
    return data_yaml


def test_real_only_experiment_trains_predicts_and_publishes_offline_reports(tmp_path):
    data_yaml = _create_dataset(tmp_path / "prepared")
    config = ExperimentConfig(
        data_yaml=data_yaml,
        output_dir=tmp_path / "reports",
        model_output_dir=tmp_path / "models",
        trials=(ExperimentTrialConfig("real_only", 0.0),),
        model="yolo11n.yaml",
        image_size=64,
        batch_size=1,
        epochs=1,
        workers=0,
        patience=1,
        save_period=1,
        close_mosaic=0,
        amp=False,
        device="cpu",
        seed=17,
        deterministic=True,
        resume=False,
        budget_policy="same_optimizer_steps",
        bootstrap_iterations=50,
    )

    results = ExperimentRunner(config).run()

    assert len(results) == 1
    result = results[0]
    assert result["synthetic_count"] == 0
    assert result["night_time"]["test_count"] == 2
    assert result["detection_metrics"]["map50"] is not None
    assert Path(result["checkpoints"]["best"]).is_file()
    assert Path(result["sample_metrics"]).is_file()
    assert (tmp_path / "reports" / "experiment_results.csv").is_file()
    comparison = json.loads(
        (tmp_path / "reports" / "experiment_comparison.json").read_text(
            encoding="utf-8"
        )
    )
    assert comparison["results"][0]["controls"]["evaluation_split"] == "real_night_test"
    assert (tmp_path / "reports" / "performance_comparison.png").is_file()
