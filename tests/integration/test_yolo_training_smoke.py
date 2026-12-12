import json
import csv
from pathlib import Path

import pytest
import yaml
from PIL import Image, ImageDraw

from src.training.yolo_trainer import YOLOTrainer, YOLOTrainingOptions


pytest.importorskip("ultralytics")
pytest.importorskip("torch")


def _create_tiny_real_dataset(root: Path) -> Path:
    manifest = []
    for split in ("train", "val", "test"):
        image = root / "images" / split / f"{split}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        canvas = Image.new("RGB", (64, 64), (25, 30, 40))
        ImageDraw.Draw(canvas).rectangle((20, 20, 44, 44), fill=(220, 100, 30))
        canvas.save(image)

        label = root / "labels" / split / f"{split}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.375 0.375\n", encoding="utf-8")
        manifest.append(
            {
                "image_path": str(image.relative_to(root)),
                "label_path": str(label.relative_to(root)),
                "split": "validation" if split == "val" else split,
                "source_kind": "real",
            }
        )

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
    with (root / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)
    return data_yaml


def test_one_epoch_cpu_training_and_test_evaluation(tmp_path):
    from ultralytics import settings
    from ultralytics.utils import checks

    original_settings = dict(settings)
    original_online = checks.ONLINE
    root = tmp_path / "prepared"
    data_yaml = _create_tiny_real_dataset(root)
    options = YOLOTrainingOptions(
        data_yaml=data_yaml,
        project_dir=tmp_path / "models" / "yolo",
        run_name="cpu-smoke",
        report_path=tmp_path / "reports" / "baseline_metrics.json",
        model="yolo11n.yaml",
        pretrained=False,
        pretrained_weights=None,
        image_size=64,
        batch_size=1,
        epochs=1,
        workers=0,
        patience=1,
        save_period=1,
        close_mosaic=0,
        amp=False,
        device="cpu",
        seed=7,
        deterministic=True,
        evaluation_split="test",
        conf=0.001,
        iou=0.6,
        max_det=100,
        resume=False,
    )

    report = YOLOTrainer(options).train()

    assert Path(report["checkpoints"]["best"]).is_file()
    assert Path(report["checkpoints"]["last"]).is_file()
    assert report["evaluation_split"] == "test"
    assert report["dataset"]["images_by_split"]["test"] == 1
    report_path = tmp_path / "reports" / "baseline_metrics.json"
    assert report_path.is_file()
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["metric_status"]["map50"] == "computed"
    assert saved_report["per_class"][0]["class_name"] == "animal"
    assert saved_report["confusion_matrix"] is not None
    assert dict(settings) == original_settings
    assert checks.ONLINE == original_online
