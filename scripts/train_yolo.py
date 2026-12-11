"""Train a real-only YOLO detector and evaluate its held-out split."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from src.training.yolo_trainer import YOLOTrainer, YOLOTrainingOptions
from src.utils.config import ConfigError, load_config

logger = logging.getLogger("train_yolo")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train an Ultralytics YOLO baseline using only provenance-verified "
            "real images, then evaluate the held-out split."
        )
    )
    parser.add_argument(
        "--profile",
        choices=("local", "dgx"),
        default=os.environ.get("WILDLIFE_PROFILE", "local"),
    )
    parser.add_argument("--data-yaml", "--data", dest="data_yaml")
    parser.add_argument("--config", help="Override configs/yolo.yaml.")
    parser.add_argument("--project", help="Override the model output project directory.")
    parser.add_argument("--run-name", help="Override the run/checkpoint directory name.")
    parser.add_argument("--report", help="Override the baseline metrics JSON path.")
    parser.add_argument("--model", help="YOLO architecture YAML or an existing local .pt.")
    parser.add_argument(
        "--weights",
        help="Optional existing local pretrained checkpoint; no weights are downloaded.",
    )
    parser.add_argument("--device", help="auto, cpu, cuda, or GPU indices such as 0,1.")
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--save-period", type=int)
    parser.add_argument("--close-mosaic", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--evaluation-split",
        choices=("test", "validation"),
    )
    pretrained = parser.add_mutually_exclusive_group()
    pretrained.add_argument("--pretrained", dest="pretrained", action="store_true")
    pretrained.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.set_defaults(pretrained=None)
    amp = parser.add_mutually_exclusive_group()
    amp.add_argument("--amp", dest="amp", action="store_true")
    amp.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=None)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", dest="resume", action="store_true")
    resume.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=None)
    return parser


def _read_model_config(path: Path) -> dict[str, Any]:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ConfigError(f"Cannot read YOLO configuration {path}: {error}") from error
    if not isinstance(document, dict) or not isinstance(document.get("yolo"), dict):
        raise ConfigError("YOLO configuration must contain a 'yolo' mapping.")
    return dict(document["yolo"])


def _validate_model_settings(settings: dict[str, Any]) -> None:
    required = (
        "model",
        "image_size",
        "batch_size",
        "epochs",
        "workers",
        "patience",
        "save_period",
        "amp",
    )
    missing = [key for key in required if key not in settings]
    if missing:
        raise ConfigError(
            f"YOLO configuration is missing required setting(s): {', '.join(missing)}."
        )
    if not isinstance(settings["model"], str) or not settings["model"].strip():
        raise ConfigError("yolo.model must be a non-empty architecture or checkpoint path.")
    for key in ("image_size", "batch_size", "epochs"):
        value = settings[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConfigError(f"yolo.{key} must be a positive integer.")
    for key in ("workers", "patience"):
        value = settings[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ConfigError(f"yolo.{key} must be a non-negative integer.")
    if (
        not isinstance(settings["save_period"], int)
        or isinstance(settings["save_period"], bool)
        or settings["save_period"] < -1
    ):
        raise ConfigError("yolo.save_period must be >= -1.")
    for key in ("amp", "pretrained", "deterministic"):
        if key in settings and not isinstance(settings[key], bool):
            raise ConfigError(f"yolo.{key} must be true or false.")
    weights = settings.get("pretrained_weights")
    if weights is not None and not isinstance(weights, str):
        raise ConfigError("yolo.pretrained_weights must be a local path string or null.")


def run(args: argparse.Namespace) -> int:
    profile = load_config(args.profile)
    config_path = (
        Path(args.config).expanduser().resolve()
        if args.config
        else PROJECT_ROOT / "configs" / "yolo.yaml"
    )
    settings = _read_model_config(config_path)
    profile_overrides = profile.get("yolo", {})
    if not isinstance(profile_overrides, dict):
        raise ConfigError("Profile yolo configuration must be a mapping.")
    settings.update(profile_overrides)
    _validate_model_settings(settings)
    if settings.get("implementation", "ultralytics") != "ultralytics":
        raise ConfigError(
            "This installation supports the 'ultralytics' model adapter only."
        )

    data_yaml = (
        Path(args.data_yaml).expanduser().resolve()
        if args.data_yaml
        else (
            Path(profile["paths"]["processed"]).expanduser()
            / "detection"
            / "data.yaml"
        ).resolve()
    )
    project_dir = (
        Path(args.project).expanduser().resolve()
        if args.project
        else Path(profile["paths"]["yolo"]).expanduser().resolve()
    )
    report_path = (
        Path(args.report).expanduser().resolve()
        if args.report
        else (Path(profile["paths"]["reports"]) / "baseline_metrics.json").resolve()
    )
    model_spec = args.model or str(settings["model"])
    weights_value = args.weights or settings.get("pretrained_weights")
    pretrained = (
        args.pretrained
        if args.pretrained is not None
        else bool(settings.get("pretrained", False))
    )
    if weights_value is not None:
        if args.pretrained is False:
            raise ConfigError("--no-pretrained conflicts with --weights.")
        pretrained = True
    model_is_checkpoint = Path(model_spec).suffix.lower() == ".pt"
    if model_is_checkpoint and args.pretrained is False:
        raise ConfigError(
            "--no-pretrained conflicts with --model pointing to a .pt checkpoint."
        )
    pretrained = pretrained or model_is_checkpoint
    options = YOLOTrainingOptions(
        data_yaml=data_yaml,
        project_dir=project_dir,
        run_name=args.run_name or str(settings.get("run_name", "baseline")),
        report_path=report_path,
        model=model_spec,
        pretrained=pretrained,
        pretrained_weights=(
            Path(weights_value).expanduser().resolve()
            if weights_value is not None
            else None
        ),
        image_size=(
            settings["image_size"] if args.image_size is None else args.image_size
        ),
        batch_size=(
            settings["batch_size"] if args.batch_size is None else args.batch_size
        ),
        epochs=settings["epochs"] if args.epochs is None else args.epochs,
        workers=settings["workers"] if args.workers is None else args.workers,
        patience=settings["patience"] if args.patience is None else args.patience,
        save_period=(
            settings["save_period"]
            if args.save_period is None
            else args.save_period
        ),
        close_mosaic=(
            settings.get("close_mosaic", 10)
            if args.close_mosaic is None
            else args.close_mosaic
        ),
        amp=settings["amp"] if args.amp is None else args.amp,
        device=args.device or str(settings.get("device", profile["runtime"]["device"])),
        seed=profile["project"]["seed"] if args.seed is None else args.seed,
        deterministic=bool(settings.get("deterministic", True)),
        evaluation_split=args.evaluation_split
        or str(settings.get("evaluation_split", "test")),
        conf=float(settings.get("conf", 0.001)),
        iou=float(settings.get("iou", 0.6)),
        max_det=int(settings.get("max_det", 300)),
        resume=(
            profile["training"]["resume"]
            if args.resume is None
            else args.resume
        ),
    )
    report = YOLOTrainer(options).train()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    logger.info("Baseline metrics written to %s", report_path)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return run(args)
    except (
        ConfigError,
        FileNotFoundError,
        FileExistsError,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
    ) as error:
        logger.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
