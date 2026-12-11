"""YAML configuration loading, environment expansion, and validation."""

from __future__ import annotations

import math
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when configuration cannot be loaded or is invalid."""


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _expand_environment(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name, default = match.groups()
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        raise ConfigError(f"Required environment variable {name} is not set.")

    return _ENV_PATTERN.sub(replace, value)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            loaded = yaml.safe_load(file)
    except OSError as error:
        raise ConfigError(f"Cannot read configuration file {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid YAML in {path}: {error}") from error

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"Expected a YAML mapping in {path}.")
    return loaded


def validate_config(config: dict[str, Any]) -> None:
    required_sections = ("runtime", "data", "paths", "training")
    for section in required_sections:
        if not isinstance(config.get(section), dict):
            raise ConfigError(f"Missing or invalid '{section}' configuration section.")

    runtime = config["runtime"]
    data = config["data"]
    training = config["training"]
    paths = config["paths"]

    if runtime.get("profile") not in {"local", "dgx"}:
        raise ConfigError("runtime.profile must be either 'local' or 'dgx'.")
    if runtime.get("device") not in {"auto", "cpu", "cuda"}:
        raise ConfigError("runtime.device must be 'auto', 'cpu', or 'cuda'.")
    for key in ("root", "zip_path"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ConfigError(f"data.{key} must be a non-empty path string.")
    for key in (
        "checkpoints",
        "logs",
        "reports",
        "manifests",
        "extracted",
        "fixtures",
        "processed",
        "synthetic",
        "yolo",
    ):
        if not isinstance(paths.get(key), str) or not paths[key].strip():
            raise ConfigError(f"paths.{key} must be a non-empty path string.")

    workers = runtime.get("workers")
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 0:
        raise ConfigError("runtime.workers must be a non-negative integer.")

    for key, value in (
        ("data.image_size", data.get("image_size")),
        ("data.batch_size", data.get("batch_size")),
        ("training.epochs", training.get("epochs")),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConfigError(f"{key} must be a positive integer.")

    if training.get("precision") not in {"fp32", "fp16", "bf16"}:
        raise ConfigError("training.precision must be 'fp32', 'fp16', or 'bf16'.")
    if not isinstance(training.get("amp"), bool):
        raise ConfigError("training.amp must be true or false.")

    yolo = config.get("yolo")
    if yolo is not None:
        if not isinstance(yolo, dict):
            raise ConfigError("yolo must be a mapping.")
        if "implementation" in yolo and yolo["implementation"] != "ultralytics":
            raise ConfigError("yolo.implementation must be 'ultralytics'.")
        if "model" in yolo and (
            not isinstance(yolo["model"], str) or not yolo["model"].strip()
        ):
            raise ConfigError("yolo.model must be a non-empty string.")
        if "device" in yolo and (
            not isinstance(yolo["device"], str) or not yolo["device"].strip()
        ):
            raise ConfigError("yolo.device must be a non-empty device selector.")
        for key in ("image_size", "batch_size", "epochs", "max_det"):
            if key in yolo and (
                not isinstance(yolo[key], int)
                or isinstance(yolo[key], bool)
                or yolo[key] <= 0
            ):
                raise ConfigError(f"yolo.{key} must be a positive integer.")
        for key in ("workers", "patience", "close_mosaic"):
            if key in yolo and (
                not isinstance(yolo[key], int)
                or isinstance(yolo[key], bool)
                or yolo[key] < 0
            ):
                raise ConfigError(f"yolo.{key} must be a non-negative integer.")
        if "save_period" in yolo and (
            not isinstance(yolo["save_period"], int)
            or isinstance(yolo["save_period"], bool)
            or yolo["save_period"] < -1
        ):
            raise ConfigError("yolo.save_period must be >= -1.")
        for key in ("pretrained", "amp", "deterministic"):
            if key in yolo and not isinstance(yolo[key], bool):
                raise ConfigError(f"yolo.{key} must be true or false.")
        if "evaluation_split" in yolo and yolo["evaluation_split"] not in {
            "validation",
            "test",
        }:
            raise ConfigError("yolo.evaluation_split must be 'validation' or 'test'.")
        for key in ("conf", "iou"):
            if key in yolo and (
                not isinstance(yolo[key], (int, float))
                or isinstance(yolo[key], bool)
                or not math.isfinite(yolo[key])
                or not 0 <= yolo[key] <= 1
            ):
                raise ConfigError(f"yolo.{key} must be finite and in [0, 1].")

    split = data.get("split")
    if not isinstance(split, dict):
        raise ConfigError("data.split must be a mapping.")
    split_values = []
    for name in ("train", "validation", "test"):
        value = split.get(name)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ConfigError(f"data.split.{name} must be a finite non-negative fraction.")
        split_values.append(value)
    if not math.isclose(sum(split_values), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ConfigError("data.split train/validation/test fractions must sum to 1.")
    if split["train"] <= 0:
        raise ConfigError("data.split.train must be positive.")
    group_fields = split.get("group_fields")
    if not isinstance(group_fields, list) or any(
        not isinstance(field, str) or not field.strip() for field in group_fields
    ):
        raise ConfigError("data.split.group_fields must be a list of non-empty strings.")

    preprocessing = config.get("preprocessing")
    if not isinstance(preprocessing, dict):
        raise ConfigError("Missing or invalid 'preprocessing' configuration section.")
    if preprocessing.get("resize_mode") not in {
        "letterbox",
        "center_crop",
        "stretch",
    }:
        raise ConfigError("preprocessing.resize_mode is not supported.")
    if preprocessing.get("normalization") not in {
        "minus_one_one",
        "zero_one",
        "none",
    }:
        raise ConfigError("preprocessing.normalization is not supported.")
    if preprocessing.get("output_format") not in {"jpg", "jpeg", "png", "webp"}:
        raise ConfigError("preprocessing.output_format must be jpg/jpeg/png/webp.")
    if not isinstance(preprocessing.get("cache_enabled"), bool):
        raise ConfigError("preprocessing.cache_enabled must be true or false.")
    if not isinstance(preprocessing.get("cache_dir"), str) or not preprocessing[
        "cache_dir"
    ].strip():
        raise ConfigError("preprocessing.cache_dir must be a non-empty path string.")
    quality = preprocessing.get("quality")
    if not isinstance(quality, dict):
        raise ConfigError("preprocessing.quality must be a mapping.")
    for key in ("min_width", "min_height", "min_file_size"):
        value = quality.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ConfigError(f"preprocessing.quality.{key} must be a positive integer.")

    cyclegan = config.get("cyclegan")
    if cyclegan is not None:
        if not isinstance(cyclegan, dict):
            raise ConfigError("cyclegan must be a mapping.")
        for section in ("model", "training"):
            if section in cyclegan and not isinstance(cyclegan[section], dict):
                raise ConfigError(f"cyclegan.{section} must be a mapping.")
        model_config = cyclegan.get("model", {})
        for key in (
            "input_channels",
            "output_channels",
            "generator_filters",
            "discriminator_filters",
            "discriminator_layers",
        ):
            if key in model_config and (
                not isinstance(model_config[key], int)
                or isinstance(model_config[key], bool)
                or model_config[key] <= 0
            ):
                raise ConfigError(f"cyclegan.model.{key} must be a positive integer.")
        if "residual_blocks" in model_config and (
            not isinstance(model_config["residual_blocks"], int)
            or isinstance(model_config["residual_blocks"], bool)
            or model_config["residual_blocks"] < 0
        ):
            raise ConfigError("cyclegan.model.residual_blocks must be non-negative.")
        if "generator_dropout" in model_config and (
            not isinstance(model_config["generator_dropout"], (int, float))
            or isinstance(model_config["generator_dropout"], bool)
            or not 0 <= model_config["generator_dropout"] < 1
        ):
            raise ConfigError("cyclegan.model.generator_dropout must be in [0, 1).")
        cycle_training = cyclegan.get("training", {})
        for key in (
            "learning_rate",
            "beta1",
            "lambda_adversarial",
            "lambda_cycle",
            "lambda_identity",
        ):
            if key not in cycle_training:
                continue
            value = cycle_training[key]
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ConfigError(f"cyclegan.training.{key} must be a finite number.")
            if key == "learning_rate" and value <= 0:
                raise ConfigError("cyclegan.training.learning_rate must be positive.")
            if key == "beta1" and not 0 <= value < 1:
                raise ConfigError("cyclegan.training.beta1 must be in [0, 1).")
            if key.startswith("lambda_") and value < 0:
                raise ConfigError(f"cyclegan.training.{key} must be non-negative.")
        if cycle_training.get("gan_mode", "lsgan") not in {"lsgan", "vanilla"}:
            raise ConfigError("cyclegan.training.gan_mode is not supported.")
        if cycle_training.get("scheduler", "linear") not in {"linear", "constant"}:
            raise ConfigError("cyclegan.training.scheduler is not supported.")
        if "decay_start_epoch" in cycle_training:
            value = cycle_training["decay_start_epoch"]
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ConfigError(
                    "cyclegan.training.decay_start_epoch must be a positive integer."
                )
        for key in ("checkpoint_every_epochs", "log_every_steps"):
            if key in cycle_training:
                value = cycle_training[key]
                lower_bound = 0 if key == "checkpoint_every_epochs" else 1
                if (
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or value < lower_bound
                ):
                    raise ConfigError(f"cyclegan.training.{key} is out of range.")

    distributed = runtime.get("distributed")
    if not isinstance(distributed, dict):
        raise ConfigError("runtime.distributed must be a mapping.")
    world_size = distributed.get("world_size")
    if not isinstance(world_size, int) or isinstance(world_size, bool) or world_size < 1:
        raise ConfigError("runtime.distributed.world_size must be a positive integer.")


def load_config(profile: str, config_dir: Path | None = None) -> dict[str, Any]:
    """Load base.yaml and a profile overlay, expand env vars, then validate."""
    if profile not in {"local", "dgx"}:
        raise ConfigError("Profile must be either 'local' or 'dgx'.")

    directory = config_dir or (_PROJECT_ROOT / "configs")
    base = _read_yaml(directory / "base.yaml")
    overlay = _read_yaml(directory / f"{profile}.yaml")
    config = _expand_environment(_deep_merge(base, overlay))
    validate_config(config)
    return config
