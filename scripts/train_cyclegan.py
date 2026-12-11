"""Train the CycleGAN model from prepared day/night domain folders."""

from __future__ import annotations

import argparse
import csv
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.data.cyclegan_dataset import (
    CycleGANUnpairedDataset,
    create_cyclegan_dataloader,
)
from src.data.preprocessor import ImagePreprocessor
from src.models.cyclegan import CycleGAN
from src.training.checkpoint_manager import CheckpointManager
from src.training.cyclegan_trainer import CycleGANTrainer
from src.utils.config import ConfigError, load_config

logger = logging.getLogger("train_cyclegan")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a CycleGAN using preprocessed unpaired day/night images."
    )
    parser.add_argument(
        "--profile",
        choices=("local", "dgx"),
        default=os.environ.get("WILDLIFE_PROFILE", "local"),
    )
    parser.add_argument("--data-dir", help="CycleGAN directory containing species_manifest.csv.")
    parser.add_argument("--config", help="Override the CycleGAN model/training YAML.")
    parser.add_argument("--checkpoint-dir", help="Override the configured checkpoint directory.")
    parser.add_argument("--log-dir", help="Override the TensorBoard log directory.")
    parser.add_argument("--epochs", type=int, help="Override profile training.epochs.")
    parser.add_argument("--batch-size", type=int, help="Override profile data.batch_size.")
    parser.add_argument("--workers", type=int, help="Override profile runtime.workers.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, help="Override project.seed.")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", dest="resume", action="store_true")
    resume.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=None)
    return parser


def _read_cyclegan_config(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except OSError as error:
        raise ConfigError(f"Cannot read CycleGAN configuration {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid CycleGAN YAML in {path}: {error}") from error
    if not isinstance(config, dict):
        raise ConfigError("CycleGAN configuration must be a YAML mapping.")
    if not isinstance(config.get("model"), dict) or not isinstance(
        config.get("training"), dict
    ):
        raise ConfigError("CycleGAN configuration requires model and training mappings.")
    return config


def _load_manifest_records(data_dir: Path) -> list[dict[str, Any]]:
    manifest_path = data_dir / "species_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing CycleGAN species manifest: {manifest_path}. "
            "Run scripts.prepare_dataset first."
        )
    with manifest_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    records: list[dict[str, Any]] = []
    for row in rows:
        relative_path = row.get("cyclegan_image_path")
        if not relative_path:
            continue
        record = dict(row)
        record["processed_image_path"] = relative_path
        record["processing_status"] = "processed"
        records.append(record)
    if not any(
        row.get("dataset_split") == "train" and row.get("domain") == "day"
        for row in records
    ) or not any(
        row.get("dataset_split") == "train" and row.get("domain") == "night"
        for row in records
    ):
        raise ValueError(
            "The CycleGAN manifest must contain at least one training image in "
            "both day and night domains."
        )
    return records


def _seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def run(args: argparse.Namespace) -> int:
    profile = load_config(args.profile)
    cycle_config_path = (
        Path(args.config).expanduser().resolve()
        if args.config
        else PROJECT_ROOT / "configs" / "cyclegan.yaml"
    )
    cycle_config = _read_cyclegan_config(cycle_config_path)
    profile_cycle = profile.get("cyclegan", {})
    if not isinstance(profile_cycle, dict):
        raise ConfigError("The profile cyclegan section must be a mapping.")
    model_config = dict(cycle_config["model"])
    profile_model = profile_cycle.get("model", {})
    profile_training = profile_cycle.get("training", {})
    if not isinstance(profile_model, dict) or not isinstance(profile_training, dict):
        raise ConfigError("cyclegan.model and cyclegan.training must be mappings.")
    model_config.update(profile_model)
    training_config = dict(cycle_config["training"])
    training_config.update(profile_training)

    epochs = profile["training"]["epochs"] if args.epochs is None else args.epochs
    batch_size = (
        profile["data"]["batch_size"]
        if args.batch_size is None
        else args.batch_size
    )
    workers = profile["runtime"]["workers"] if args.workers is None else args.workers
    seed = profile["project"]["seed"] if args.seed is None else args.seed
    if epochs <= 0 or batch_size <= 0 or workers < 0:
        raise ValueError("epochs/batch-size must be positive and workers non-negative.")
    if seed < 0:
        raise ValueError("seed must be non-negative.")

    training_config["epochs"] = epochs
    training_config["decay_start_epoch"] = min(
        int(training_config.get("decay_start_epoch", max(1, epochs // 2))),
        epochs,
    )
    data_root = Path(profile["data"]["root"]).expanduser()
    default_data_dir = (
        Path(profile["paths"]["processed"]) / data_root.name / "cyclegan"
    )
    data_dir = (
        Path(args.data_dir).expanduser().resolve()
        if args.data_dir
        else default_data_dir.resolve()
    )
    records = _load_manifest_records(data_dir)
    seed_generator = _seed_everything(seed)

    model = CycleGAN(
        input_channels=int(model_config.get("input_channels", 3)),
        output_channels=int(model_config.get("output_channels", 3)),
        generator_filters=int(model_config.get("generator_filters", 64)),
        discriminator_filters=int(model_config.get("discriminator_filters", 64)),
        residual_blocks=int(model_config.get("residual_blocks", 9)),
        discriminator_layers=int(model_config.get("discriminator_layers", 3)),
        generator_dropout=float(model_config.get("generator_dropout", 0.0)),
    )
    model.initialize_weights()

    preprocessing = profile["preprocessing"]
    image_preprocessor = ImagePreprocessor(
        resolution=profile["data"]["image_size"],
        resize_mode=preprocessing["resize_mode"],
        normalization="minus_one_one",
    )
    train_dataset = CycleGANUnpairedDataset(
        records,
        data_dir,
        split="train",
        preprocessor=image_preprocessor,
        seed=seed,
    )
    train_loader = create_cyclegan_dataloader(
        train_dataset,
        batch_size=batch_size,
        workers=workers,
        pin_memory=profile["data"]["pin_memory"],
        shuffle=True,
        generator=seed_generator,
    )

    validation_records = [
        row for row in records if row.get("dataset_split") == "validation"
    ]
    validation_loader = None
    if any(row.get("domain") == "day" for row in validation_records) and any(
        row.get("domain") == "night" for row in validation_records
    ):
        validation_dataset = CycleGANUnpairedDataset(
            records,
            data_dir,
            split="validation",
            preprocessor=image_preprocessor,
            seed=seed,
        )
        validation_loader = create_cyclegan_dataloader(
            validation_dataset,
            batch_size=batch_size,
            workers=workers,
            pin_memory=profile["data"]["pin_memory"],
            shuffle=False,
            generator=seed_generator,
        )
    else:
        logger.warning(
            "No paired-domain validation split is available; preservation evaluation "
            "will be reported as not evaluated."
        )

    checkpoint_dir = (
        Path(args.checkpoint_dir).expanduser().resolve()
        if args.checkpoint_dir
        else (Path(profile["paths"]["checkpoints"]) / "cyclegan" / args.profile).resolve()
    )
    log_dir = (
        Path(args.log_dir).expanduser().resolve()
        if args.log_dir
        else (
            Path(profile["paths"]["logs"])
            / "cyclegan"
            / args.profile
            / f"seed-{seed}"
        ).resolve()
    )
    checkpoint_manager = CheckpointManager(checkpoint_dir)
    trainer = CycleGANTrainer(
        model,
        device=args.device or profile["runtime"]["device"],
        learning_rate=float(training_config.get("learning_rate", 2e-4)),
        beta1=float(training_config.get("beta1", 0.5)),
        lambda_adversarial=float(training_config.get("lambda_adversarial", 1.0)),
        lambda_cycle=float(training_config.get("lambda_cycle", 10.0)),
        lambda_identity=float(training_config.get("lambda_identity", 5.0)),
        gan_mode=str(training_config.get("gan_mode", "lsgan")),
        epochs=epochs,
        scheduler=str(training_config.get("scheduler", "linear")),
        decay_start_epoch=training_config["decay_start_epoch"],
        amp=profile["training"]["amp"],
        precision=profile["training"]["precision"],
        max_grad_norm=training_config.get("max_grad_norm"),
        checkpoint_manager=checkpoint_manager,
        checkpoint_every_epochs=int(
            training_config.get("checkpoint_every_epochs", 1)
        ),
        log_dir=log_dir,
        log_every_steps=int(training_config.get("log_every_steps", 10)),
        checkpoint_metadata={
            "model": model_config,
            "training": training_config,
            "resolution": profile["data"]["image_size"],
        },
    )
    resume = profile["training"]["resume"] if args.resume is None else args.resume
    logger.info(
        "Starting CycleGAN profile=%s data=%s device=%s epochs=%d batch_size=%d",
        args.profile,
        data_dir,
        trainer.device,
        epochs,
        batch_size,
    )
    history = trainer.fit(
        train_loader,
        validation_loader=validation_loader,
        resume=resume,
    )
    logger.info("CycleGAN run finished with %d completed epochs.", len(history))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return run(args)
    except (ConfigError, FileNotFoundError, OSError, ValueError, RuntimeError) as error:
        logger.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
