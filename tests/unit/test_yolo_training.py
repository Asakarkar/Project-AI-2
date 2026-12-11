import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from src.evaluation.detection_metrics import detection_metrics_from_result
from src.models.yolo_adapter import UltralyticsYOLOAdapter
from src.training.yolo_trainer import (
    YOLOTrainer,
    YOLOTrainingOptions,
    validate_real_detection_dataset,
)
from PIL import Image, ImageDraw


def _prepared_yolo_dataset(root: Path) -> Path:
    rows = []
    for split in ("train", "val", "test"):
        image_path = root / "images" / split / f"{split}.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (64, 64), (20, 30, 40))
        ImageDraw.Draw(image).rectangle((16, 16, 48, 48), fill=(240, 40, 30))
        image.save(image_path)
        label_path = root / "labels" / split / f"{split}.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        rows.append(
            {
                "image_path": f"images/{split}/{split}.png",
                "label_path": f"labels/{split}/{split}.txt",
                "split": "validation" if split == "val" else split,
                "source_kind": "real",
                "source_image_path": f"{split}.png",
            }
        )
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
    with (root / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return root / "data.yaml"


def _options(root: Path, data_yaml: Path) -> YOLOTrainingOptions:
    return YOLOTrainingOptions(
        data_yaml=data_yaml,
        project_dir=root / "models" / "yolo",
        run_name="baseline",
        report_path=root / "reports" / "baseline_metrics.json",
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


def test_real_only_dataset_requires_matching_provenance_manifest(tmp_path):
    data_yaml = _prepared_yolo_dataset(tmp_path / "dataset")
    details = validate_real_detection_dataset(data_yaml)
    assert details["class_names"] == ["animal"]
    assert details["source_kinds"] == ["real"]
    assert details["images_by_split"] == {
        "train": 1,
        "validation": 1,
        "test": 1,
    }

    manifest_path = data_yaml.parent / "manifest.csv"
    text = manifest_path.read_text(encoding="utf-8").replace(
        ",real,", ",synthetic,", 1
    )
    manifest_path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="Synthetic detector rows"):
        validate_real_detection_dataset(data_yaml)


def test_dataset_yaml_download_commands_are_rejected(tmp_path):
    data_yaml = _prepared_yolo_dataset(tmp_path / "dataset")
    document = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    document["download"] = "print('not allowed')"
    data_yaml.write_text(yaml.safe_dump(document), encoding="utf-8")

    with pytest.raises(ValueError, match="automatic dataset downloads are disabled"):
        validate_real_detection_dataset(data_yaml)


@pytest.mark.parametrize(
    "label",
    ["2 0.5 0.5 0.5 0.5", "0 0.5 0.5 1.5 0.5", "0 nan 0.5 0.5 0.5"],
)
def test_invalid_class_ids_and_boxes_fail_before_training(tmp_path, label):
    data_yaml = _prepared_yolo_dataset(tmp_path / "dataset")
    (data_yaml.parent / "labels" / "train" / "train.txt").write_text(
        label + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="YOLO"):
        validate_real_detection_dataset(data_yaml)


def test_metrics_are_normalized_without_fabricating_missing_values():
    box = SimpleNamespace(
        mp=0.8,
        mr=0.5,
        map50=0.7,
        map=0.4,
        p=np.array([0.8]),
        r=np.array([0.5]),
        f1=np.array([0.6153846]),
        ap_class_index=np.array([0]),
        ap=np.array([[0.7, 0.5]]),
    )
    result = SimpleNamespace(
        box=box,
        names={0: "elephant"},
        confusion_matrix=SimpleNamespace(matrix=np.array([[5, 1], [2, 0]])),
    )
    metrics = detection_metrics_from_result(
        result,
        class_names=["elephant", "lion"],
        evaluation_split="test",
    )
    assert metrics["precision"] == pytest.approx(0.8)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(2 * 0.8 * 0.5 / 1.3)
    assert metrics["map50"] == pytest.approx(0.7)
    assert metrics["per_class"][0]["map50_95"] == pytest.approx(0.6)
    assert metrics["per_class"][1]["class_name"] == "lion"
    assert metrics["per_class"][1]["map50"] is None
    assert metrics["confusion_matrix"]["matrix"] == [[5, 1], [2, 0]]

    unavailable = detection_metrics_from_result(
        SimpleNamespace(),
        class_names=["elephant", "lion"],
        evaluation_split="test",
    )
    assert unavailable["map50"] is None
    assert unavailable["metric_status"]["map50"] == "not_available"


def test_trainer_writes_baseline_metrics_and_checkpoints_with_adapter(tmp_path):
    data_yaml = _prepared_yolo_dataset(tmp_path / "dataset")

    class FakeAdapter:
        last_confusion_matrix = SimpleNamespace(matrix=np.array([[3, 0], [1, 0]]))

        def train(self, options):
            weights = options.project_dir / options.run_name / "weights"
            weights.mkdir(parents=True)
            (weights / "best.pt").write_bytes(b"test-best-checkpoint")
            (weights / "last.pt").write_bytes(b"test-last-checkpoint")
            return {
                "best_checkpoint": str(weights / "best.pt"),
                "last_checkpoint": str(weights / "last.pt"),
                "resumed": False,
                "training_results": {"loss": 0.25},
            }

        def evaluate(
            self,
            checkpoint,
            *,
            data_yaml,
            split,
            image_size,
            batch_size,
            workers,
            device,
            confidence,
            iou,
            max_det,
            project_dir,
            run_name,
        ):
            assert split == "test"
            assert Path(checkpoint).is_file()
            return SimpleNamespace(
                box=SimpleNamespace(
                    mp=0.75,
                    mr=0.5,
                    map50=0.6,
                    map=0.35,
                    p=np.array([0.75]),
                    r=np.array([0.5]),
                    f1=np.array([0.6]),
                    ap_class_index=np.array([0]),
                    ap=np.array([[0.6, 0.4]]),
                ),
                names={0: "animal"},
            )

    report = YOLOTrainer(
        _options(tmp_path, data_yaml),
        model_adapter=FakeAdapter(),
    ).train()

    assert report["experiment"] == "baseline_real_only"
    assert report["precision"] == pytest.approx(0.75)
    assert report["evaluation_split"] == "test"
    assert report["confusion_matrix"]["matrix"] == [[3, 0], [1, 0]]
    assert Path(report["checkpoints"]["best"]).is_file()
    assert Path(report["checkpoints"]["last"]).is_file()
    assert (tmp_path / "reports" / "baseline_metrics.json").is_file()
    assert (
        tmp_path
        / "models"
        / "yolo"
        / "baseline"
        / "run_metadata.json"
    ).is_file()


def test_yolo_adapter_refuses_missing_pretrained_weights_without_downloading():
    with pytest.raises(FileNotFoundError, match="automatic downloads are disabled"):
        UltralyticsYOLOAdapter("missing-local-weights.pt")
