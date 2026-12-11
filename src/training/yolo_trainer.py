"""Reproducible, real-only YOLO training and held-out evaluation."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import random
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import yaml

from src.evaluation.detection_metrics import detection_metrics_from_result
from src.models.yolo_adapter import UltralyticsYOLOAdapter

logger = logging.getLogger(__name__)
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "test": "test",
}


@dataclass(frozen=True)
class YOLOTrainingOptions:
    data_yaml: Path
    project_dir: Path
    run_name: str
    report_path: Path
    model: str
    pretrained: bool
    pretrained_weights: Path | None
    image_size: int
    batch_size: int
    epochs: int
    workers: int
    patience: int
    save_period: int
    close_mosaic: int
    amp: bool
    device: str
    seed: int
    deterministic: bool
    evaluation_split: str
    conf: float
    iou: float
    max_det: int
    resume: bool = True
    allow_synthetic_training: bool = False
    night_only_test: bool = False


class YOLOModelAdapter(Protocol):
    def train(self, options: YOLOTrainingOptions) -> dict[str, Any]: ...

    def evaluate(
        self,
        checkpoint: str | Path,
        *,
        data_yaml: str | Path,
        split: str,
        image_size: int,
        batch_size: int,
        workers: int,
        device: str,
        confidence: float,
        iou: float,
        max_det: int,
        project_dir: str | Path,
        run_name: str,
    ) -> Any: ...


def _resolve_device(device: str, torch_module: Any = torch) -> str:
    normalized = str(device).strip().lower()
    if normalized == "auto":
        return "0" if torch_module.cuda.is_available() else "cpu"
    if normalized == "cpu":
        return "cpu"
    if normalized == "cuda":
        if not torch_module.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available.")
        return "0"
    tokens = normalized.split(",")
    if not tokens or any(not token.isdigit() for token in tokens):
        raise ValueError("device must be auto, cpu, cuda, or comma-separated GPU indices.")
    if len(set(tokens)) != len(tokens):
        raise ValueError("GPU device indices must be unique.")
    if not torch_module.cuda.is_available():
        raise RuntimeError("GPU indices were requested but CUDA is unavailable.")
    device_count = torch_module.cuda.device_count()
    invalid = [token for token in tokens if int(token) >= device_count]
    if invalid:
        raise ValueError(
            f"Requested GPU indices {invalid}; only {device_count} device(s) are available."
        )
    return ",".join(tokens)


def _seed_everything(seed: int, deterministic: bool) -> None:
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def _class_names(value: Any) -> list[str]:
    if isinstance(value, list) and all(
        isinstance(name, str) and name.strip() for name in value
    ):
        names = [name.strip() for name in value]
    elif isinstance(value, dict):
        try:
            ordered = sorted(value.items(), key=lambda item: int(item[0]))
        except (TypeError, ValueError) as error:
            raise ValueError("YOLO class names must use contiguous integer IDs.") from error
        if [int(key) for key, _ in ordered] != list(range(len(ordered))):
            raise ValueError("YOLO class IDs must be contiguous starting at zero.")
        if not all(isinstance(name, str) and name.strip() for _, name in ordered):
            raise ValueError("Every YOLO class name must be a non-empty string.")
        names = [name.strip() for _, name in ordered]
    else:
        raise ValueError("YOLO data.yaml must provide a non-empty names list or mapping.")
    if not names or len({name.casefold() for name in names}) != len(names):
        raise ValueError("YOLO class names must be non-empty and unique.")
    return names


def _resolve_dataset_path(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _images_for_split(value: Any, root: Path) -> set[Path]:
    entries = value if isinstance(value, list) else [value]
    images: set[Path] = set()
    for entry in entries:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("YOLO data.yaml split paths must be non-empty strings.")
        path = _resolve_dataset_path(entry, root)
        if path.is_dir():
            images.update(
                item.resolve()
                for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
            )
        elif path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES:
            images.add(path)
        elif path.is_file() and path.suffix.lower() == ".txt":
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError) as error:
                raise ValueError(f"Cannot read YOLO image list {path}: {error}") from error
            for line in lines:
                image_ref = line.strip()
                if image_ref:
                    image_path = Path(image_ref).expanduser()
                    images.add(
                        image_path.resolve()
                        if image_path.is_absolute()
                        else (path.parent / image_path).resolve()
                    )
        else:
            raise FileNotFoundError(f"YOLO split path does not exist: {path}")
    missing = [str(path) for path in images if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"YOLO split references missing image(s): {missing[:5]}")
    return images


def _validate_yolo_label_file(path: Path, class_count: int) -> None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise ValueError(f"Cannot read YOLO label {path}: {error}") from error
    for line_number, line in enumerate(lines, start=1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(
                f"Invalid YOLO label at {path}:{line_number}; expected class_id x_center "
                "y_center width height."
            )
        try:
            class_id = int(fields[0])
            x_center, y_center, width, height = (float(value) for value in fields[1:])
        except ValueError as error:
            raise ValueError(
                f"Invalid numeric YOLO label at {path}:{line_number}."
            ) from error
        if class_id < 0 or class_id >= class_count:
            raise ValueError(
                f"YOLO class ID {class_id} at {path}:{line_number} is outside "
                f"[0, {class_count - 1}]."
            )
        coordinates = (x_center, y_center, width, height)
        if (
            not all(math.isfinite(value) for value in coordinates)
            or width <= 0
            or height <= 0
            or x_center < 0
            or x_center > 1
            or y_center < 0
            or y_center > 1
            or x_center - width / 2 < 0
            or x_center + width / 2 > 1
            or y_center - height / 2 < 0
            or y_center + height / 2 > 1
        ):
            raise ValueError(
                f"Invalid or out-of-bounds YOLO box at {path}:{line_number}."
            )


def _source_identities(row: dict[str, str]) -> set[str]:
    identities: set[str] = set()
    for field in ("source_image_path", "source_image_id", "checksum"):
        value = str(row.get(field) or "").strip()
        if not value:
            continue
        if field == "source_image_path":
            value = os.path.normcase(os.path.normpath(value.replace("/", os.sep)))
        elif field == "checksum":
            value = value.lower()
        identities.add(f"{field}:{value}")
    return identities


def _night_domain(value: str | None) -> bool:
    normalized = str(value or "").strip().lower().replace("_", "-").replace(" ", "-")
    return normalized in {"night", "nighttime", "night-time", "nocturnal"}


def validate_real_detection_dataset(
    data_yaml: str | Path,
    *,
    evaluation_split: str = "test",
    allow_synthetic_training: bool = False,
    night_only_test: bool = False,
) -> dict[str, Any]:
    """Validate split/provenance safety, defaulting to a real-only dataset."""
    data_path = Path(data_yaml).expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"YOLO dataset YAML does not exist: {data_path}")
    try:
        document = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"Cannot parse YOLO dataset YAML {data_path}: {error}") from error
    if not isinstance(document, dict):
        raise ValueError("YOLO dataset YAML must contain a mapping.")
    if "download" in document:
        raise ValueError(
            "YOLO dataset YAML must not define a download command; automatic "
            "dataset downloads are disabled."
        )
    names = _class_names(document.get("names"))
    root = _resolve_dataset_path(document.get("path", "."), data_path.parent)
    split_names = _SPLIT_ALIASES
    image_sets: dict[str, set[Path]] = {}
    for yaml_name, canonical_name in split_names.items():
        if yaml_name not in document:
            continue
        current = _images_for_split(document[yaml_name], root)
        image_sets.setdefault(canonical_name, set()).update(current)
    if not image_sets.get("train"):
        raise ValueError("YOLO dataset must contain at least one real training image.")
    if not image_sets.get("validation"):
        raise ValueError("YOLO dataset must contain at least one validation image.")
    if not image_sets.get(evaluation_split):
        raise ValueError(
            f"YOLO dataset has no images in the configured evaluation split "
            f"{evaluation_split!r}."
        )

    manifest_path = data_path.parent / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"YOLO training requires the provenance manifest {manifest_path}. "
            "Prepare the dataset with scripts.prepare_annotations."
        )
    try:
        with manifest_path.open("r", encoding="utf-8", newline="") as file:
            manifest_rows = list(csv.DictReader(file))
    except (OSError, UnicodeError, csv.Error) as error:
        raise ValueError(f"Cannot parse detector manifest {manifest_path}: {error}") from error
    if not manifest_rows:
        raise ValueError("Detector provenance manifest contains no image rows.")
    manifest_images: dict[str, set[Path]] = defaultdict(set)
    heldout_source_identities: set[str] = set()
    for row in manifest_rows:
        split = split_names.get(str(row.get("split", "")).lower())
        if split in {"validation", "test"} and row.get("source_kind") == "real":
            heldout_source_identities.update(_source_identities(row))
    source_kinds: set[str] = set()
    image_counts_by_kind: dict[str, int] = defaultdict(int)
    for row in manifest_rows:
        source_kind = str(row.get("source_kind") or "").strip().lower()
        if source_kind not in {"real", "synthetic"}:
            raise ValueError(
                f"Unsupported detector source_kind {source_kind!r} for "
                f"{row.get('image_path')!r}."
            )
        split = split_names.get(str(row.get("split", "")).lower())
        if split is None:
            raise ValueError(
                f"Manifest contains an unsupported split for {row.get('image_path')!r}."
            )
        if source_kind == "synthetic" and (
            not allow_synthetic_training or split != "train"
        ):
            raise ValueError(
                "Synthetic detector rows are permitted only in the training split "
                "of a synthetic-enhanced experiment."
            )
        if source_kind == "synthetic":
            source_split = str(row.get("source_split") or "").strip().lower()
            normalized_source_split = split_names.get(source_split)
            if normalized_source_split in {"validation", "test"}:
                raise ValueError(
                    "Synthetic detector row descends from a validation/test source: "
                    f"{row.get('image_path')!r}."
                )
            source_ids = _source_identities(row)
            if not source_ids:
                raise ValueError(
                    "Synthetic detector row has no source-image provenance: "
                    f"{row.get('image_path')!r}."
                )
            if source_ids & heldout_source_identities:
                raise ValueError(
                    "Synthetic detector row descends from a real validation/test image: "
                    f"{row.get('image_path')!r}."
                )
        if split == "test" and night_only_test and not _night_domain(
            row.get("domain")
        ):
            raise ValueError(
                "Night-time evaluation requires domain=night for every test image; "
                f"got {row.get('domain')!r} for {row.get('image_path')!r}."
            )
        image_value = row.get("image_path")
        label_value = row.get("label_path")
        if not image_value or not label_value:
            raise ValueError("Every detector manifest row needs image_path and label_path.")
        image_path = _resolve_dataset_path(image_value, data_path.parent)
        label_path = _resolve_dataset_path(label_value, data_path.parent)
        try:
            image_path.relative_to(root)
            label_path.relative_to(root)
        except ValueError as error:
            raise ValueError(
                "Baseline manifest image/label paths must remain inside the prepared dataset root."
            ) from error
        if not image_path.is_file() or image_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            raise FileNotFoundError(f"Manifest image is missing or unsupported: {image_path}")
        if not label_path.is_file():
            raise FileNotFoundError(f"Manifest YOLO label is missing: {label_path}")
        _validate_yolo_label_file(label_path, len(names))
        manifest_images[split].add(image_path)
        source_kinds.add(source_kind)
        image_counts_by_kind[source_kind] += 1
    for split in ("train", "validation", "test"):
        yaml_images = image_sets.get(split, set())
        rows = manifest_images.get(split, set())
        if yaml_images != rows:
            raise ValueError(
                f"YOLO {split} images do not exactly match the provenance manifest "
                f"(YAML={len(yaml_images)}, manifest={len(rows)})."
            )
    return {
        "data_yaml": str(data_path),
        "dataset_root": str(root),
        "manifest_path": str(manifest_path),
        "class_names": names,
        "class_count": len(names),
        "images_by_split": {
            split: len(image_sets.get(split, set()))
            for split in ("train", "validation", "test")
        },
        "source_kinds": sorted(source_kinds),
        "images_by_source_kind": dict(sorted(image_counts_by_kind.items())),
    }


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False, sort_keys=True)
            file.write("\n")
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, torch.Tensor):
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable.")


class YOLOTrainer:
    """Train a real-only detector, resume checkpoints, then evaluate held-out data."""

    def __init__(
        self,
        options: YOLOTrainingOptions,
        *,
        model_adapter: YOLOModelAdapter | None = None,
    ):
        self.options = options
        self.device = _resolve_device(options.device)
        self.adapter = model_adapter

    @staticmethod
    def validate_options(options: YOLOTrainingOptions) -> None:
        if not options.run_name or Path(options.run_name).name != options.run_name:
            raise ValueError("run_name must be a plain directory name.")
        for name, value in (
            ("image_size", options.image_size),
            ("batch_size", options.batch_size),
            ("epochs", options.epochs),
            ("max_det", options.max_det),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if options.workers < 0 or options.patience < 0:
            raise ValueError("workers and patience must be non-negative.")
        if options.save_period < -1 or options.close_mosaic < 0:
            raise ValueError("save_period must be >= -1 and close_mosaic non-negative.")
        if options.seed < 0:
            raise ValueError("seed must be non-negative.")
        for name, value in (("conf", options.conf), ("iou", options.iou)):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} must be finite and in [0, 1].")
        if options.evaluation_split not in {"validation", "test"}:
            raise ValueError("evaluation_split must be 'validation' or 'test'.")

    def train(self) -> dict[str, Any]:
        self.validate_options(self.options)
        options = self.options
        dataset_info = validate_real_detection_dataset(
            options.data_yaml,
            evaluation_split=options.evaluation_split,
            allow_synthetic_training=options.allow_synthetic_training,
            night_only_test=options.night_only_test,
        )
        _seed_everything(options.seed, options.deterministic)
        if self.adapter is None:
            self.adapter = UltralyticsYOLOAdapter(
                options.model,
                pretrained=options.pretrained,
                pretrained_weights=options.pretrained_weights,
            )
        adapter = self.adapter
        project_dir = options.project_dir.expanduser().resolve()
        run_dir = project_dir / options.run_name
        last_checkpoint = run_dir / "weights" / "last.pt"
        if run_dir.exists() and any(run_dir.iterdir()):
            if not options.resume or not last_checkpoint.is_file():
                raise FileExistsError(
                    f"YOLO run directory already contains data: {run_dir}. "
                    "Resume from last.pt or choose a new run name."
                )
        resolved_options = YOLOTrainingOptions(
            **{
                **options.__dict__,
                "data_yaml": options.data_yaml.expanduser().resolve(),
                "project_dir": project_dir,
                "report_path": options.report_path.expanduser().resolve(),
                "device": self.device,
            }
        )
        run_metadata = {
            "experiment": "baseline_real_only",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in resolved_options.__dict__.items()
            },
            "dataset": dataset_info,
            "reproducibility": {
                "seed": options.seed,
                "deterministic": options.deterministic,
            },
        }
        _atomic_json(run_dir / "run_metadata.json", run_metadata)
        train_result = adapter.train(resolved_options)
        best_checkpoint = Path(train_result["best_checkpoint"]).resolve()
        last_path = Path(train_result["last_checkpoint"]).resolve()
        if not best_checkpoint.is_file() or not last_path.is_file():
            raise RuntimeError("YOLO adapter did not produce both best.pt and last.pt.")

        validation_result = adapter.evaluate(
            best_checkpoint,
            data_yaml=resolved_options.data_yaml,
            split=options.evaluation_split,
            image_size=options.image_size,
            batch_size=options.batch_size,
            workers=options.workers,
            device=self.device,
            confidence=options.conf,
            iou=options.iou,
            max_det=options.max_det,
            project_dir=run_dir,
            run_name=options.run_name,
        )
        evaluation_metrics = detection_metrics_from_result(
            validation_result,
            class_names=dataset_info["class_names"],
            evaluation_split=options.evaluation_split,
            confusion_matrix=getattr(adapter, "last_confusion_matrix", None),
        )
        try:
            from importlib.metadata import PackageNotFoundError, version

            ultralytics_version = version("ultralytics")
        except PackageNotFoundError:
            ultralytics_version = None
        report = {
            "experiment": "baseline_real_only",
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "model": {
                "implementation": "ultralytics",
                "architecture": options.model,
                "pretrained": options.pretrained,
                "pretrained_weights": (
                    str(options.pretrained_weights)
                    if options.pretrained_weights
                    else None
                ),
                "ultralytics_version": ultralytics_version,
            },
            "training": {
                "epochs": options.epochs,
                "batch_size": options.batch_size,
                "image_size": options.image_size,
                "workers": options.workers,
                "patience": options.patience,
                "amp_enabled": bool(options.amp and self.device != "cpu"),
                "device": self.device,
                "seed": options.seed,
                "deterministic": options.deterministic,
                "resumed": bool(train_result.get("resumed", False)),
            },
            "dataset": dataset_info,
            "checkpoints": {
                "best": str(best_checkpoint),
                "last": str(last_path),
                "run_dir": str(run_dir),
            },
            "training_results": _json_safe(
                train_result.get("training_results", {})
            ),
            **evaluation_metrics,
        }
        _atomic_json(options.report_path.expanduser().resolve(), report)
        return report
