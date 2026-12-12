"""Split and preprocess a manually supplied wildlife image directory."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from src.data.cyclegan_dataset import prepare_cyclegan_dataset
from src.data.dataset_inspector import inspect_dataset
from src.data.dataset_splitter import (
    DEFAULT_GROUP_FIELDS,
    DatasetSplitError,
    split_dataset,
    write_split_manifest,
)
from src.data.image_quality import ImageQualityConfig
from src.data.preprocessor import (
    ImagePreprocessor,
    PreprocessingError,
    preprocess_records,
)
from src.utils.config import ConfigError, load_config

logger = logging.getLogger("prepare_dataset")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess a manually supplied dataset and create leakage-safe splits."
    )
    parser.add_argument(
        "--profile",
        choices=("local", "dgx"),
        default=os.environ.get("WILDLIFE_PROFILE", "local"),
    )
    parser.add_argument("--input", help="Dataset directory; defaults to the profile data.root.")
    parser.add_argument(
        "--output",
        help="Output root; defaults to <configured processed directory>/<dataset name>.",
    )
    parser.add_argument("--resolution", type=int, help="Override configured square image size.")
    parser.add_argument("--workers", type=int, help="Override configured preprocessing workers.")
    parser.add_argument("--batch-size", type=int, help="Record the training batch-size setting.")
    parser.add_argument("--seed", type=int, help="Override the configured split seed.")
    parser.add_argument("--train-fraction", type=float)
    parser.add_argument("--validation-fraction", type=float)
    parser.add_argument("--test-fraction", type=float)
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--cache", dest="cache_enabled", action="store_true")
    cache.add_argument("--no-cache", dest="cache_enabled", action="store_false")
    parser.set_defaults(cache_enabled=None)
    parser.add_argument(
        "--images-only",
        action="store_true",
        help="Preprocess images without requiring both day and night domains.",
    )
    return parser


def _write_rows(
    records: list[dict[str, Any]],
    output_path: Path,
    extra_fields: tuple[str, ...],
) -> None:
    from src.data.metadata_parser import CANONICAL_FIELDS

    fields = [*CANONICAL_FIELDS, *extra_fields]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in sorted(records, key=lambda row: str(row.get("image_path", ""))):
            row = {}
            for name in fields:
                value = record.get(name)
                if isinstance(value, (list, tuple, set, dict)):
                    value = json.dumps(value, ensure_ascii=False, sort_keys=True)
                row[name] = "" if value is None else value
            writer.writerow(row)


def _write_quality_report(rows: list[dict[str, Any]], output_path: Path) -> None:
    fields = [
        "image_path",
        "status",
        "processing_status",
        "errors",
        "warnings",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> int:
    config = load_config(args.profile)
    source_root = Path(args.input or config["data"]["root"]).expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Dataset input directory does not exist: {source_root}")

    configured_output = Path(config["paths"]["processed"])
    output_root = (
        Path(args.output).expanduser().resolve()
        if args.output
        else (configured_output / source_root.name).resolve()
    )
    try:
        output_root.relative_to(source_root)
    except ValueError:
        pass
    else:
        raise ValueError("Output directory must be outside the source dataset.")
    resolution = (
        config["data"]["image_size"]
        if args.resolution is None
        else args.resolution
    )
    workers = config["runtime"]["workers"] if args.workers is None else args.workers
    batch_size = config["data"]["batch_size"] if args.batch_size is None else args.batch_size
    seed = config["project"]["seed"] if args.seed is None else args.seed
    if resolution <= 0 or workers < 0 or batch_size <= 0:
        raise ValueError("resolution/batch-size must be positive and workers non-negative.")

    split_config = config["data"]["split"]
    fractions = {
        "train": (
            split_config["train"] if args.train_fraction is None else args.train_fraction
        ),
        "validation": (
            split_config["validation"]
            if args.validation_fraction is None
            else args.validation_fraction
        ),
        "test": split_config["test"] if args.test_fraction is None else args.test_fraction,
    }
    if any(
        value is not None
        for value in (args.train_fraction, args.validation_fraction, args.test_fraction)
    ):
        fractions["train"] = (
            args.train_fraction
            if args.train_fraction is not None
            else 1.0 - fractions["validation"] - fractions["test"]
        )

    prep_config = config["preprocessing"]
    cache_enabled = (
        prep_config["cache_enabled"]
        if args.cache_enabled is None
        else args.cache_enabled
    )
    preprocessor = ImagePreprocessor(
        resolution=resolution,
        resize_mode=prep_config["resize_mode"],
        normalization=prep_config["normalization"],
        cache_enabled=cache_enabled,
        cache_dir=prep_config["cache_dir"] if cache_enabled else None,
    )
    quality_config = ImageQualityConfig(**prep_config["quality"])

    inspection = inspect_dataset(source_root, checksum=True)
    quality_by_path = {
        row["image_path"]: row for row in inspection["quality"]
    }
    invalid_rows = [
        {
            "image_path": record["image_path"],
            "status": "invalid",
            "processing_status": "rejected",
            "errors": quality_by_path.get(record["image_path"], {}).get(
                "error", "Image failed decoding during dataset inspection."
            ),
            "warnings": "",
        }
        for record in inspection["records"]
        if not record["is_valid"]
    ]
    source_records = [
        record for record in inspection["records"] if record["is_valid"]
    ]
    if not source_records:
        raise ValueError("No valid supported images were found in the input dataset.")

    split_result = split_dataset(
        source_records,
        fractions=fractions,
        seed=seed,
        group_fields=tuple(split_config.get("group_fields", DEFAULT_GROUP_FIELDS)),
    )
    output_root.mkdir(parents=True, exist_ok=True)
    split_manifest = write_split_manifest(
        split_result["records"], output_root / "split_manifest.csv"
    )

    preprocessing = preprocess_records(
        split_result["records"],
        source_root,
        output_root / "images",
        preprocessor,
        workers=workers,
        quality_config=quality_config,
        output_format=prep_config["output_format"],
    )
    processed_manifest = output_root / "preprocessed_manifest.csv"
    _write_rows(
        preprocessing["records"],
        processed_manifest,
        (
            "processed_image_path",
            "processing_status",
            "quality_status",
            "quality_errors",
            "quality_warnings",
            "split_group",
            "is_synthetic",
            "source_image_path",
            "source_dataset_root",
            "source_image_absolute_path",
            "source_image_id",
        ),
    )

    quality_rows = invalid_rows + preprocessing["quality_report"]
    _write_quality_report(quality_rows, output_root / "image_quality_report.csv")
    cycle_result = None
    if not args.images_only:
        cycle_result = prepare_cyclegan_dataset(
            preprocessing["records"],
            output_root / "images",
            output_root / "cyclegan",
        )

    summary = {
        "input_root": str(source_root),
        "output_root": str(output_root),
        "profile": args.profile,
        "resolution": resolution,
        "resize_mode": prep_config["resize_mode"],
        "normalization": prep_config["normalization"],
        "workers": workers,
        "batch_size": batch_size,
        "seed": seed,
        "fractions": split_result["fractions"],
        "group_fields": split_result["group_fields"],
        "group_count": split_result["group_count"],
        "images_by_split": split_result["images_by_split"],
        "preprocessed_count": preprocessing["processed_count"],
        "rejected_count": preprocessing["rejected_count"] + len(invalid_rows),
        "split_manifest": str(split_manifest),
        "preprocessed_manifest": str(processed_manifest),
        "quality_report": str(output_root / "image_quality_report.csv"),
        "cyclegan": cycle_result,
    }
    (output_root / "preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["rejected_count"] == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return run(args)
    except (ConfigError, DatasetSplitError, PreprocessingError, FileNotFoundError, OSError, ValueError) as error:
        logger.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
