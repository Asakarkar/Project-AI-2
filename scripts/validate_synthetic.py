"""Evaluate synthetic-image quality without inventing model-based metrics."""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from src.evaluation.synthetic_quality import evaluate_synthetic_dataset
from src.generation.image_generator import resolve_inference_device
from src.utils.config import ConfigError, load_config

logger = logging.getLogger("validate_synthetic")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate generated image integrity, diversity, and species identity. "
            "FID/KID and species acceptance require explicit offline model plugins."
        )
    )
    parser.add_argument(
        "--synthetic-dir",
        default=os.environ.get("WILDLIFE_SYNTHETIC_DIR"),
        help="Synthetic output root containing metadata/*.json.",
    )
    parser.add_argument("--real-night-dir", help="Held-out real night-time reference images for FID/KID.")
    parser.add_argument("--report-dir", help="Report output directory.")
    parser.add_argument("--classifier-plugin", help="Trusted plugin factory as module:factory.")
    parser.add_argument("--feature-extractor-plugin", help="Trusted offline feature model factory as module:factory.")
    parser.add_argument("--lpips-plugin", help="Trusted LPIPS model factory as module:factory.")
    parser.add_argument("--profile", choices=("local", "dgx"), default=os.environ.get("WILDLIFE_PROFILE", "local"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--species-confidence-threshold", type=float)
    parser.add_argument("--blur-variance-min", type=float)
    parser.add_argument("--phash-distance", type=int)
    parser.add_argument("--feature-batch-size", type=int)
    parser.add_argument("--max-metric-images", type=int)
    parser.add_argument("--kid-subsets", type=int)
    parser.add_argument("--kid-subset-size", type=int)
    parser.add_argument("--preview-limit", type=int)
    parser.add_argument("--seed", type=int)
    return parser


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except OSError as error:
        raise ConfigError(f"Cannot read validation configuration {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(config, dict):
        raise ConfigError(f"Expected YAML mapping in {path}.")
    return config


def _load_plugin(specification: str | None) -> Any:
    if not specification:
        return None
    module_name, separator, factory_name = specification.partition(":")
    if not separator or not module_name or not factory_name:
        raise ValueError("Plugin must use module.path:factory_name syntax.")
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise RuntimeError(f"Cannot import plugin module {module_name}: {error}") from error
    factory = getattr(module, factory_name, None)
    if not callable(factory):
        raise ValueError(f"Plugin factory is not callable: {specification}")
    try:
        return factory()
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise RuntimeError(f"Plugin factory failed ({specification}): {error}") from error


def run(args: argparse.Namespace) -> dict[str, Any]:
    profile = load_config(args.profile)
    config_path = PROJECT_ROOT / "configs" / "generation.yaml"
    generation_yaml = _read_yaml(config_path)
    generation = generation_yaml.get("generation")
    if not isinstance(generation, dict):
        raise ConfigError("generation.yaml must contain a generation mapping.")
    validation = generation.get("validation", {})
    if not isinstance(validation, dict):
        raise ConfigError("generation.validation must be a mapping.")

    synthetic_dir = (
        Path(args.synthetic_dir).expanduser().resolve()
        if args.synthetic_dir
        else Path(profile["paths"]["synthetic"]).expanduser().resolve()
    )
    report_dir = (
        Path(args.report_dir).expanduser().resolve()
        if args.report_dir
        else (Path(profile["paths"]["reports"]).expanduser().resolve())
    )
    device = resolve_inference_device(args.device or profile["runtime"]["device"])

    def setting(argument: Any, default: Any) -> Any:
        return default if argument is None else argument

    classifier = _load_plugin(args.classifier_plugin)
    feature_extractor = _load_plugin(args.feature_extractor_plugin)
    lpips_metric = _load_plugin(args.lpips_plugin)
    if classifier is not None and not callable(getattr(classifier, "predict", None)):
        raise ValueError("Species classifier plugin must implement predict(image).")
    if feature_extractor is not None and not callable(feature_extractor):
        raise ValueError("Feature extractor plugin must be callable.")
    if lpips_metric is not None and not callable(lpips_metric):
        raise ValueError("LPIPS plugin must be callable.")

    return evaluate_synthetic_dataset(
        synthetic_dir,
        report_dir,
        classifier=classifier,
        feature_extractor=feature_extractor,
        lpips_metric=lpips_metric,
        real_night_dir=args.real_night_dir,
        device=device,
        confidence_threshold=setting(
            args.species_confidence_threshold,
            validation.get("species_confidence_threshold", 0.7),
        ),
        blur_variance_min=setting(
            args.blur_variance_min,
            validation.get("blur_variance_min"),
        ),
        phash_distance=setting(
            args.phash_distance,
            validation.get("phash_distance", 4),
        ),
        feature_batch_size=setting(
            args.feature_batch_size,
            validation.get("feature_batch_size", 16),
        ),
        max_metric_images=setting(
            args.max_metric_images,
            validation.get("max_metric_images", 5000),
        ),
        kid_subsets=setting(
            args.kid_subsets,
            validation.get("kid_subsets", 10),
        ),
        kid_subset_size=setting(
            args.kid_subset_size,
            validation.get("kid_subset_size", 1000),
        ),
        preview_limit=setting(
            args.preview_limit,
            validation.get("preview_limit", 12),
        ),
        seed=setting(args.seed, profile["project"]["seed"]),
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        report = run(args)
    except (ConfigError, FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        logger.error("%s", error)
        return 2
    logger.info(
        "Quality validation complete: images=%d distribution=%s report=%s",
        report["total_images"],
        report["quality_distribution"],
        report["report_path"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
