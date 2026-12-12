"""Run real-only and real-plus-synthetic YOLO comparisons."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from src.experiments.experiment_config import (
    ExperimentConfig,
    ExperimentTrialConfig,
)
from src.experiments.experiment_runner import ExperimentRunner
from src.utils.config import ConfigError, load_config

logger = logging.getLogger("run_experiments")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare a real-only YOLO detector with configurable real-plus-synthetic "
            "ratios using identical real train/validation/night-test partitions."
        )
    )
    parser.add_argument(
        "--profile",
        choices=("local", "dgx"),
        default=os.environ.get("WILDLIFE_PROFILE", "local"),
    )
    parser.add_argument("--input", "--data-yaml", dest="data_yaml")
    parser.add_argument(
        "--output",
        help="Experiment output root (or set WILDLIFE_EXPERIMENT_DIR).",
    )
    parser.add_argument(
        "--model-project",
        help="Checkpoint root; defaults to the configured YOLO model directory.",
    )
    parser.add_argument(
        "--experiments-config",
        default=str(PROJECT_ROOT / "configs" / "experiments.yaml"),
    )
    parser.add_argument(
        "--yolo-config",
        default=str(PROJECT_ROOT / "configs" / "yolo.yaml"),
    )
    parser.add_argument(
        "--ratios",
        help="Comma-separated synthetic/real ratios, e.g. 0,0.25,0.5,1.",
    )
    parser.add_argument("--model")
    parser.add_argument(
        "--weights",
        help="Optional existing local checkpoint; no weights are downloaded.",
    )
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--bootstrap-iterations", type=int)
    parser.add_argument("--confidence-level", type=float)
    parser.add_argument("--prediction-confidence", type=float)
    parser.add_argument(
        "--budget-policy",
        choices=("same_optimizer_steps", "same_epochs"),
    )
    parser.add_argument("--dry-run", action="store_true")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", dest="resume", action="store_true")
    resume.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=None)
    return parser


def _read_yaml(path: Path, section: str) -> dict[str, Any]:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ConfigError(f"Cannot read {section} configuration {path}: {error}") from error
    if not isinstance(document, dict) or not isinstance(document.get(section), dict):
        raise ConfigError(f"Configuration {path} must contain a '{section}' mapping.")
    return dict(document[section])


def _parse_ratios(value: str) -> tuple[ExperimentTrialConfig, ...]:
    ratios = []
    for token in value.split(","):
        try:
            ratio = float(token.strip())
        except ValueError as error:
            raise ConfigError(f"Invalid synthetic ratio: {token!r}.") from error
        if ratio == 0:
            name = "real_only"
        else:
            percentage = ratio * 100
            rendered = f"{percentage:g}".replace(".", "p")
            name = f"synthetic_{rendered}pct"
        ratios.append(ExperimentTrialConfig(name=name, synthetic_ratio=ratio))
    return tuple(ratios)


def build_experiment_config(args: argparse.Namespace) -> ExperimentConfig:
    profile = load_config(args.profile)
    experiment_values = _read_yaml(
        Path(args.experiments_config).expanduser().resolve(),
        "experiments",
    )
    yolo_values = _read_yaml(
        Path(args.yolo_config).expanduser().resolve(),
        "yolo",
    )
    profile_yolo = profile.get("yolo", {})
    if not isinstance(profile_yolo, dict):
        raise ConfigError("Profile yolo configuration must be a mapping.")
    yolo_values.update(profile_yolo)

    data_yaml = (
        Path(args.data_yaml).expanduser().resolve()
        if args.data_yaml
        else (
            Path(profile["paths"]["processed"])
            / "detection"
            / "data.yaml"
        ).resolve()
    )
    output_dir = Path(
        args.output
        or os.environ.get("WILDLIFE_EXPERIMENT_DIR")
        or experiment_values.get("output_dir", "reports/experiments")
    ).expanduser().resolve()
    configured_trials = experiment_values.get("ratios")
    if args.ratios:
        trials = _parse_ratios(args.ratios)
    else:
        if not isinstance(configured_trials, list):
            raise ConfigError("experiments.ratios must be a YAML list.")
        try:
            trials = tuple(
                ExperimentTrialConfig(
                    name=str(item["name"]),
                    synthetic_ratio=float(item["synthetic_ratio"]),
                )
                for item in configured_trials
                if isinstance(item, dict)
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ConfigError(
                "Each experiments.ratios entry needs a name and numeric synthetic_ratio."
            ) from error
        if len(trials) != len(configured_trials):
            raise ConfigError("Each experiments.ratios entry must be a mapping.")

    model = args.model or str(yolo_values.get("model", "yolo11n.yaml"))
    weights_value = args.weights or yolo_values.get("pretrained_weights")
    model_is_checkpoint = Path(model).suffix.lower() == ".pt"
    pretrained = bool(yolo_values.get("pretrained", False)) or bool(
        weights_value
    ) or model_is_checkpoint
    if pretrained and weights_value is None and not model_is_checkpoint:
        raise ConfigError(
            "Pretrained mode requires --weights or yolo.pretrained_weights pointing "
            "to an existing local checkpoint."
        )
    if weights_value is not None and model_is_checkpoint:
        raise ConfigError("Choose either --model with a .pt file or --weights, not both.")

    common = profile["training"]
    yolo = yolo_values
    config = ExperimentConfig(
        data_yaml=data_yaml,
        output_dir=output_dir,
        trials=trials,
        model=model,
        image_size=yolo.get("image_size") if args.image_size is None else args.image_size,
        batch_size=yolo.get("batch_size") if args.batch_size is None else args.batch_size,
        epochs=yolo.get("epochs") if args.epochs is None else args.epochs,
        workers=yolo.get("workers") if args.workers is None else args.workers,
        patience=yolo.get("patience", 20),
        save_period=yolo.get("save_period", 5),
        close_mosaic=yolo.get("close_mosaic", 10),
        amp=yolo.get("amp", common["amp"]),
        device=args.device or yolo.get("device", profile["runtime"]["device"]),
        seed=profile["project"]["seed"] if args.seed is None else args.seed,
        deterministic=yolo.get("deterministic", True),
        resume=(
            profile["training"]["resume"]
            if args.resume is None
            else args.resume
        ),
        pretrained=pretrained,
        pretrained_weights=(
            Path(weights_value).expanduser().resolve()
            if weights_value is not None
            else None
        ),
        model_output_dir=(
            Path(args.model_project).expanduser().resolve()
            if args.model_project
            else Path(profile["paths"]["yolo"]).expanduser().resolve()
            / "experiments"
        ),
        budget_policy=args.budget_policy or experiment_values.get(
            "budget_policy",
            "same_optimizer_steps",
        ),
        night_domain=str(experiment_values.get("night_domain", "night")),
        evaluation_confidence=float(
            experiment_values.get("evaluation_confidence", 0.001)
        ),
        prediction_confidence=(
            args.prediction_confidence
            if args.prediction_confidence is not None
            else float(experiment_values.get("prediction_confidence", 0.25))
        ),
        match_iou=float(experiment_values.get("match_iou", 0.5)),
        bootstrap_iterations=(
            args.bootstrap_iterations
            if args.bootstrap_iterations is not None
            else int(experiment_values.get("bootstrap_iterations", 1000))
        ),
        confidence_level=(
            args.confidence_level
            if args.confidence_level is not None
            else float(experiment_values.get("confidence_level", 0.95))
        ),
        evaluation_iou=float(yolo.get("iou", 0.6)),
        evaluation_max_det=int(yolo.get("max_det", 300)),
    )
    config.validate()
    return config


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = build_experiment_config(args)
        runner = ExperimentRunner(config)
        if args.dry_run:
            print(json.dumps(runner.dry_run(), indent=2, ensure_ascii=False))
            return 0
        results = runner.run()
        print(
            json.dumps(
                {
                    "output_dir": str(config.output_dir),
                    "completed_experiments": [item["experiment"] for item in results],
                    "results_csv": str(config.output_dir / "experiment_results.csv"),
                    "comparison_json": str(
                        config.output_dir / "experiment_comparison.json"
                    ),
                    "comparison_plot": str(
                        config.output_dir / "performance_comparison.png"
                    ),
                },
                indent=2,
            )
        )
        return 0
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
