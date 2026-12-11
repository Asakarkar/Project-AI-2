"""Prepare COCO, YOLO, or classified wildlife images for YOLO training."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from src.annotations.annotation_manager import prepare_detection_dataset
from src.data.dataset_splitter import DEFAULT_GROUP_FIELDS, DatasetSplitError
from src.utils.config import ConfigError, load_config

logger = logging.getLogger("prepare_annotations")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert valid COCO/YOLO boxes into a provenance-tracked YOLO dataset. "
            "Image-level classification labels are never converted into boxes."
        )
    )
    parser.add_argument("--input", required=True, help="Annotated real dataset directory.")
    parser.add_argument(
        "--output",
        help="Output dataset root; defaults to <configured processed path>/detection.",
    )
    parser.add_argument(
        "--synthetic-dir",
        help="Optional generation output root containing images/ and metadata/.",
    )
    parser.add_argument(
        "--class-map",
        help="Optional YAML mapping of source class names to canonical class names.",
    )
    parser.add_argument(
        "--manual-synthetic-labels",
        help=(
            "Optional directory of human-corrected YOLO TXT files named after each "
            "generated image. Class IDs use the output data.yaml class order."
        ),
    )
    parser.add_argument(
        "--profile",
        choices=("local", "dgx"),
        default=os.environ.get("WILDLIFE_PROFILE", "local"),
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--train-fraction", type=float)
    parser.add_argument("--validation-fraction", type=float)
    parser.add_argument("--test-fraction", type=float)
    parser.add_argument("--preview-limit", type=int, default=24)
    parser.add_argument(
        "--group-fields",
        nargs="+",
        choices=DEFAULT_GROUP_FIELDS,
        help=(
            "Grouping metadata fields used to prevent leakage. SHA-256 checksums "
            "are always kept together, even when this option is omitted."
        ),
    )
    parser.add_argument("--geometry-minimum-matches", type=int, default=8)
    parser.add_argument("--geometry-tolerance-fraction", type=float, default=0.02)
    return parser


def run(args: argparse.Namespace) -> int:
    config = load_config(args.profile)
    input_root = Path(args.input).expanduser().resolve()
    output_root = (
        Path(args.output).expanduser().resolve()
        if args.output
        else Path(config["paths"]["processed"]).expanduser().resolve() / "detection"
    )
    split_config = config["data"]["split"]
    fractions = {
        "train": split_config["train"],
        "validation": split_config["validation"],
        "test": split_config["test"],
    }
    if args.train_fraction is not None:
        fractions["train"] = args.train_fraction
    if args.validation_fraction is not None:
        fractions["validation"] = args.validation_fraction
    if args.test_fraction is not None:
        fractions["test"] = args.test_fraction
    if (
        any(
            value is not None
            for value in (
                args.train_fraction,
                args.validation_fraction,
                args.test_fraction,
            )
        )
        and args.train_fraction is None
    ):
        fractions["train"] = 1.0 - fractions["validation"] - fractions["test"]

    summary = prepare_detection_dataset(
        input_root,
        output_root,
        synthetic_dir=args.synthetic_dir,
        class_mapping_path=args.class_map,
        manual_synthetic_labels_dir=args.manual_synthetic_labels,
        split_fractions=fractions,
        seed=config["project"]["seed"] if args.seed is None else args.seed,
        group_fields=(
            tuple(args.group_fields)
            if args.group_fields is not None
            else tuple(split_config["group_fields"])
        ),
        preview_limit=args.preview_limit,
        geometry_minimum_matches=args.geometry_minimum_matches,
        geometry_tolerance_fraction=args.geometry_tolerance_fraction,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if summary["errors"] else 0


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
        DatasetSplitError,
        FileNotFoundError,
        FileExistsError,
        OSError,
        ValueError,
    ) as error:
        logger.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
