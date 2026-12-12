"""Offline command-line tools for archive ingestion and dataset reports."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from src.data.archive_handler import ArchiveError, extract_archive, inspect_archive
from src.data.dataset_detector import detect_dataset_paths, is_yolo_config
from src.data.dataset_inspector import inspect_dataset
from src.data.dataset_statistics import generate_statistics
from src.data.dataset_validator import validate_dataset
from src.data.fixture_generator import generate_artificial_fixtures
from src.data.adapters.coco_adapter import is_coco_document
from src.utils.config import ConfigError, load_config
from src.data.adapters.base_adapter import DatasetStructure

logger = logging.getLogger("src.data")


def build_parser() -> argparse.ArgumentParser:
    config = load_config(os.environ.get("WILDLIFE_PROFILE", "local"))
    paths = config["paths"]
    data_config = config["data"]
    parser = argparse.ArgumentParser(
        prog="python -m src.data.cli",
        description="Inspect, extract, analyze, and validate a manually supplied image dataset.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser(
        "inspect", help="Inspect a ZIP archive or an existing dataset directory."
    )
    inspect_source = inspect_parser.add_mutually_exclusive_group(required=True)
    inspect_source.add_argument("--zip", dest="zip_path")
    inspect_source.add_argument("--input", dest="input_dir")
    inspect_parser.add_argument(
        "--format",
        choices=(
            "classification_species",
            "classification_domain",
            "yolo_detection",
            "coco_detection",
            "custom_images",
        ),
        help="Explicitly choose an adapter when automatic format detection is uncertain.",
    )

    extract_parser = commands.add_parser("extract", help="Safely extract a ZIP archive.")
    extract_parser.add_argument(
        "--zip", dest="zip_path", default=data_config["zip_path"]
    )
    extract_parser.add_argument(
        "--output",
        default=paths["extracted"],
        help="Extraction directory (configured by WILDLIFE_EXTRACTION_DIR or YAML).",
    )

    for name, help_text in (
        ("analyze", "Generate manifest, statistics, quality, and structure reports."),
        ("validate", "Validate image and annotation references."),
        ("report", "Generate all analysis and validation outputs."),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--input", dest="input_dir", required=True)
        command.add_argument(
            "--report-dir",
            default=paths["reports"],
        )
        command.add_argument(
            "--manifest",
            default=paths["manifests"],
        )
        command.add_argument("--source-dataset")
        command.add_argument(
            "--format",
            choices=(
                "classification_species",
                "classification_domain",
                "yolo_detection",
                "coco_detection",
                "custom_images",
            ),
            help="Override automatic dataset format detection.",
        )

    fixture_parser = commands.add_parser(
        "make-fixtures", help="Create artificial, clearly labelled test images."
    )
    fixture_parser.add_argument(
        "--output",
        default=paths["fixtures"],
        help="Output directory for artificial test fixtures.",
    )
    fixture_parser.add_argument("--count", type=int, default=6)
    fixture_parser.add_argument("--seed", type=int, default=7)
    return parser


def _detect_zip_structure(
    zip_path: str | Path, format_override: str | None = None
) -> DatasetStructure:
    with zipfile.ZipFile(zip_path) as archive:
        names = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
        structure = detect_dataset_paths(names)
        # Inspect JSON schemas in-place; do not extract archive contents to detect COCO.
        for name in structure.metadata_files:
            if Path(name).suffix.lower() != ".json":
                continue
            try:
                with archive.open(name) as file:
                    document = json.load(file)
            except (KeyError, OSError, UnicodeError, json.JSONDecodeError):
                continue
            if is_coco_document(document):
                structure = replace(
                    structure,
                    dataset_format="coco_detection",
                    confidence="high",
                    annotation_format="coco",
                    annotation_directories=sorted(
                        set(
                            structure.annotation_directories
                            + [str(Path(name).parent.as_posix())]
                        )
                    ),
                    species_labels=sorted(
                        {
                            str(category["name"])
                            for category in document["categories"]
                            if isinstance(category.get("name"), str)
                        }
                    ),
                    notes=[
                        note
                        for note in structure.notes
                        if "no recognized class" not in note.lower()
                    ],
                )
                break
        if structure.dataset_format != "coco_detection" and structure.image_count:
            has_images_folder = any(
                part.lower() == "images"
                for entry in names
                if Path(entry).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                for part in Path(entry.replace("\\", "/")).parts[:-1]
            )
            if has_images_folder:
                for name in structure.metadata_files:
                    if Path(name).name.lower() not in {"data.yaml", "dataset.yaml"}:
                        continue
                    try:
                        with archive.open(name) as file:
                            document = yaml.safe_load(file)
                    except (KeyError, OSError, UnicodeError, yaml.YAMLError):
                        continue
                    if is_yolo_config(document):
                        class_names = (
                            document.get("names")
                            if isinstance(document, dict)
                            else None
                        )
                        if isinstance(class_names, list):
                            labels = [str(value) for value in class_names]
                        elif isinstance(class_names, dict):
                            try:
                                labels = [
                                    str(value)
                                    for _, value in sorted(
                                        class_names.items(),
                                        key=lambda item: int(item[0]),
                                    )
                                ]
                            except (TypeError, ValueError):
                                logger.warning(
                                    "YOLO class names in %s have non-numeric IDs.",
                                    name,
                                )
                                labels = []
                        else:
                            labels = []
                        structure = replace(
                            structure,
                            dataset_format="yolo_detection",
                            confidence="high",
                            annotation_format="yolo",
                            species_labels=labels,
                            annotation_directories=sorted(
                                set(structure.annotation_directories + ["labels"])
                            ),
                        )
                        break
        if format_override:
            annotation_format = {
                "coco_detection": "coco",
                "yolo_detection": "yolo",
                "classification_species": None,
                "classification_domain": None,
                "custom_images": None,
            }[format_override]
            structure = replace(
                structure,
                dataset_format=format_override,
                confidence="user_configured",
                annotation_format=annotation_format,
            )
        return structure


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def _inspect_input(
    input_dir: str,
    source_dataset: str | None = None,
    format_override: str | None = None,
) -> dict[str, Any]:
    inspection = inspect_dataset(
        input_dir,
        source_dataset=source_dataset,
        format_override=format_override,
    )
    structure = inspection["structure"]
    _print_json(
        {
            "input": inspection["root"],
            "structure": structure.to_dict(),
            "valid_image_count": sum(record["is_valid"] for record in inspection["records"]),
            "corrupted_image_count": len(inspection["records"])
            - sum(record["is_valid"] for record in inspection["records"]),
            "duplicate_image_count": sum(
                item["count"] - 1 for item in inspection["duplicates"]
            ),
            "missing_metadata_image_count": len(
                inspection["missing_metadata_images"]
            ),
            "metadata_notes": inspection["metadata"]["notes"],
        }
    )
    if structure.confidence != "high":
        print(
            "Format detection is uncertain. Review the structure above and configure "
            "the dataset adapter explicitly before training.",
            file=sys.stderr,
        )
    return inspection


def _run_analysis(args: argparse.Namespace, *, include_reports: bool) -> int:
    inspection = inspect_dataset(
        args.input_dir,
        source_dataset=args.source_dataset,
        format_override=args.format,
    )
    if inspection["structure"].confidence != "high":
        logger.warning(
            "Detected structure is %s-confidence; review it and use --format to "
            "select an adapter explicitly if needed.",
            inspection["structure"].confidence,
        )
    validation = validate_dataset(inspection)
    if include_reports:
        summary = generate_statistics(
            inspection,
            validation,
            args.report_dir,
            args.manifest,
        )
        _print_json(summary)
    else:
        report_dir = Path(args.report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        validation_path = report_dir / "dataset_validation.json"
        validation_path.write_text(
            json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _print_json(validation)
    return 0 if validation["valid"] else 1


def main(argv: list[str] | None = None) -> int:
    try:
        parser = build_parser()
    except ConfigError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        if args.command == "inspect":
            if args.zip_path:
                archive_info = inspect_archive(args.zip_path)
                structure = _detect_zip_structure(args.zip_path, args.format)
                _print_json(
                    {
                        "archive": archive_info.to_dict(),
                        "structure": structure.to_dict(),
                    }
                )
                if structure.confidence != "high":
                    print(
                        "Format detection is uncertain. Inspect the listed archive "
                        "members and configure an adapter if needed.",
                        file=sys.stderr,
                    )
                return 0
            _inspect_input(args.input_dir, format_override=args.format)
            return 0

        if args.command == "extract":
            def progress(current: int, total: int, name: str) -> None:
                print(f"\rExtracting {current}/{total}: {name}", end="", flush=True)

            destination = extract_archive(
                args.zip_path, args.output, progress=progress
            )
            print(f"\nExtracted dataset to {destination}")
            return 0

        if args.command in {"analyze", "report"}:
            return _run_analysis(args, include_reports=True)
        if args.command == "validate":
            return _run_analysis(args, include_reports=False)
        if args.command == "make-fixtures":
            destination = generate_artificial_fixtures(
                args.output, image_count=args.count, seed=args.seed
            )
            print(
                f"Created artificial software-test fixtures at {destination}. "
                "These are not wildlife images or scientific evidence."
            )
            return 0
    except (ArchiveError, FileNotFoundError, OSError, ValueError) as error:
        logger.error("%s", error)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
