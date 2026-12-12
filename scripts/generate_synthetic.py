"""Generate CycleGAN translations or explicitly labeled low-light simulations."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import yaml

from src.annotations.box_validator import parse_yolo_text
from src.annotations.coco_parser import parse_coco_annotations
from src.data.image_metadata import (
    SUPPORTED_IMAGE_SUFFIXES,
    inspect_image,
    sha256_file,
)
from src.generation.batch_generator import BatchImageGenerator
from src.generation.condition_manager import ConditionManager
from src.utils.config import ConfigError, load_config

logger = logging.getLogger("generate_synthetic")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_CONDITIONS = (
    "low_illumination",
    "gamma_adjustment",
    "sensor_noise",
    "spatial_illumination",
    "vignette",
    "infrared_grayscale",
    "moonlight",
    "fog",
    "rain",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate night-style images with CycleGAN or explicit pixel simulation."
        )
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="CycleGAN mode: a supported image file or directory of images.",
    )
    parser.add_argument(
        "--mode",
        choices=("cyclegan", "simulation"),
        default="cyclegan",
        help="Generation method; simulation does not load a model checkpoint.",
    )
    parser.add_argument("--checkpoint", help="Trained CycleGAN checkpoint.")
    parser.add_argument("--profile", choices=("local", "dgx"), default=os.environ.get("WILDLIFE_PROFILE", "local"))
    parser.add_argument(
        "--output-dir",
        help="Output root; simulation defaults to ena24_lowlight_sim_v1 under paths.synthetic.",
    )
    parser.add_argument(
        "--source-manifest",
        help=(
            "Optional prepared CycleGAN species manifest. When supplied, generation "
            "uses only its real daytime training rows and carries annotation lineage."
        ),
    )
    parser.add_argument("--model-config", help="CycleGAN architecture YAML override.")
    parser.add_argument("--resolution", type=int, help="Override profile image resolution.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--format", choices=("jpg", "jpeg", "png", "webp"))
    parser.add_argument(
        "--dataset-root",
        help="Simulation mode: prepared detection dataset root containing manifest.csv and data.yaml.",
    )
    parser.add_argument(
        "--dataset-manifest",
        help="Simulation mode: prepared dataset manifest; defaults to <dataset-root>/manifest.csv.",
    )
    parser.add_argument(
        "--raw-root",
        help="Simulation mode: root containing the original ENA24 images and COCO JSON.",
    )
    parser.add_argument(
        "--coco-json",
        help="Simulation mode: COCO JSON; defaults to <raw-root>/ena24.json.",
    )
    parser.add_argument(
        "--approval-manifest",
        help="Simulation mode: CSV of manually approved daytime training sources.",
    )
    parser.add_argument(
        "--source-limit",
        type=int,
        help="Simulation mode: number of distinct approved training sources to select.",
    )
    parser.add_argument(
        "--intensity",
        type=float,
        action="append",
        help="Simulation mode: low_illumination intensity (repeat for variants).",
    )
    parser.add_argument(
        "--gamma-intensity",
        type=float,
        help="Simulation mode: gamma_adjustment intensity.",
    )
    parser.add_argument(
        "--noise-intensity",
        type=float,
        help="Simulation mode: sensor_noise intensity.",
    )
    parser.add_argument(
        "--spatial-intensity",
        type=float,
        help="Simulation mode: spatial_illumination intensity.",
    )
    parser.add_argument(
        "--vignette-intensity",
        type=float,
        help="Simulation mode: vignette intensity.",
    )
    parser.add_argument(
        "--sim-preset",
        choices=("baseline", "gamma_only", "noise_only", "spatial_only", "combined"),
        help="Simulation mode: named preset from configs/generation.yaml.",
    )
    parser.add_argument("--species", help="Optional species label recorded as metadata.")
    parser.add_argument(
        "--condition",
        action="append",
        choices=SUPPORTED_CONDITIONS,
        default=[],
        help=(
            "Apply a separately recorded post-generation simulation; may be repeated."
        ),
    )
    parser.add_argument(
        "--condition-intensity",
        action="append",
        default=[],
        metavar="NAME=0.0..1.0",
        help="Set a simulated condition's intensity. Defaults to 0.5.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed used for deterministic source selection and transformations.",
    )
    parser.add_argument("--no-resume", action="store_true", help="Regenerate existing outputs.")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record a failure and continue to the next input image.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        default=None,
        help="Enable CUDA mixed-precision inference.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_false",
        dest="amp",
        help="Disable mixed-precision inference.",
    )
    parser.set_defaults(amp=None)
    return parser


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except OSError as error:
        raise ConfigError(f"Cannot read generation configuration {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(config, dict):
        raise ConfigError(f"Expected YAML mapping in {path}.")
    return config


def _parse_intensities(values: list[str], selected: list[str]) -> dict[str, float]:
    settings: dict[str, float] = {}
    for item in values:
        name, separator, raw_value = item.partition("=")
        name = name.strip().lower()
        if not separator or name not in selected:
            raise ValueError(
                f"Condition intensity must be NAME=VALUE for a selected condition: {item}"
            )
        if name in settings:
            raise ValueError(f"Condition intensity specified more than once: {name}")
        try:
            intensity = float(raw_value)
        except ValueError as error:
            raise ValueError(f"Invalid condition intensity: {item}") from error
        if not 0 <= intensity <= 1:
            raise ValueError(f"Condition intensity must be in [0, 1]: {item}")
        settings[name] = intensity
    return settings


def _approved(value: str) -> bool:
    return value.strip().casefold() in {"true", "yes", "1", "approved"}


def _normalized_relative(value: str, root: Path, label: str) -> tuple[str, Path]:
    normalized = value.replace("\\", "/").strip()
    relative = Path(normalized)
    if not normalized or relative.is_absolute() or ".." in PurePosixPath(normalized).parts:
        raise ValueError(f"{label} must be a safe path relative to its root: {value!r}")
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{label} escapes its root: {value!r}") from error
    return PurePosixPath(normalized).as_posix(), resolved


def _load_class_names(data_yaml: Path) -> list[str]:
    document = _read_yaml(data_yaml)
    names = document.get("names")
    if isinstance(names, list) and all(isinstance(name, str) for name in names):
        class_names = names
    elif isinstance(names, dict):
        try:
            class_names = [
                str(name)
                for _, name in sorted(
                    names.items(),
                    key=lambda item: int(item[0]),
                )
            ]
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid class-name mapping in {data_yaml}.") from error
    else:
        raise ValueError(f"{data_yaml} must contain a names list or indexed mapping.")
    if (
        not class_names
        or any(not name.strip() for name in class_names)
        or len({name.casefold() for name in class_names}) != len(class_names)
    ):
        raise ValueError(f"{data_yaml} must contain unique, non-empty class names.")
    return class_names


def _read_approvals(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Daytime approval manifest does not exist: {path}")
    approved_rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = set(reader.fieldnames or ())
        if "approved_daytime" not in fields or not (
            {"source_image_id", "source_image_path"} & fields
        ):
            raise ValueError(
                "Approval CSV requires approved_daytime and at least one of "
                "source_image_id or source_image_path."
            )
        for line_number, row in enumerate(reader, start=2):
            if not _approved(row.get("approved_daytime", "")):
                continue
            if not row.get("source_image_id") and not row.get("source_image_path"):
                raise ValueError(
                    f"Approved row {line_number} has no source image identity."
                )
            row["_approval_line"] = str(line_number)
            approved_rows.append(row)
    if not approved_rows:
        raise ValueError("Approval manifest contains no manually approved images.")
    return approved_rows


def _read_simulation_sources(
    *,
    dataset_root: Path,
    dataset_manifest: Path,
    raw_root: Path,
    approval_manifest: Path,
    source_limit: int,
    seed: int,
) -> tuple[list[Path], dict[str, dict[str, Any]], dict[str, Any]]:
    if source_limit <= 0:
        raise ValueError("--source-limit must be a positive integer in simulation mode.")
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Prepared dataset root does not exist: {dataset_root}")
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw dataset root does not exist: {raw_root}")
    if not dataset_manifest.is_file():
        raise FileNotFoundError(f"Prepared dataset manifest does not exist: {dataset_manifest}")

    class_names = _load_class_names(dataset_root / "data.yaml")
    by_id: dict[str, dict[str, str]] = {}
    by_source_path: dict[str, dict[str, str]] = {}
    with dataset_manifest.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required_fields = {
            "image_path",
            "label_path",
            "split",
            "source_kind",
            "source_image_path",
            "checksum",
            "source_image_id",
            "species",
        }
        missing_fields = required_fields - set(reader.fieldnames or ())
        if missing_fields:
            raise ValueError(
                f"Prepared manifest is missing fields: {', '.join(sorted(missing_fields))}"
            )
        for row in reader:
            source_id = row.get("source_image_id", "").strip()
            source_path = row.get("source_image_path", "").replace("\\", "/").strip()
            if source_id:
                if source_id in by_id:
                    raise ValueError(f"Duplicate source_image_id in dataset manifest: {source_id}")
                by_id[source_id] = row
            if source_path:
                key = PurePosixPath(source_path).as_posix().casefold()
                if key in by_source_path:
                    raise ValueError(
                        f"Duplicate source_image_path in dataset manifest: {source_path}"
                    )
                by_source_path[key] = row

    approved_records: list[tuple[dict[str, str], dict[str, str]]] = []
    seen_approval_ids: set[str] = set()
    seen_approval_paths: set[str] = set()
    for approval in _read_approvals(approval_manifest):
        source_id = approval.get("source_image_id", "").strip()
        source_path = approval.get("source_image_path", "").replace("\\", "/").strip()
        normalized_approval_path = (
            PurePosixPath(source_path).as_posix().casefold()
            if source_path
            else ""
        )
        if source_id and source_id in seen_approval_ids:
            raise ValueError(f"Duplicate approved source_image_id: {source_id}")
        if normalized_approval_path and normalized_approval_path in seen_approval_paths:
            raise ValueError(f"Duplicate approved source_image_path: {source_path}")
        if source_id:
            seen_approval_ids.add(source_id)
        if normalized_approval_path:
            seen_approval_paths.add(normalized_approval_path)

        row_by_id = by_id.get(source_id) if source_id else None
        row_by_path = (
            by_source_path.get(PurePosixPath(source_path).as_posix().casefold())
            if source_path
            else None
        )
        if source_id and source_path and (
            row_by_id is None or row_by_path is None or row_by_id is not row_by_path
        ):
            raise ValueError(
                f"Approval row {approval['_approval_line']} has mismatched source ID and path."
            )
        row = row_by_id or row_by_path
        if row is None:
            raise ValueError(
                f"Approval row {approval['_approval_line']} does not match the prepared manifest."
            )
        split = row.get("split", "").strip().casefold()
        if split != "train" or row.get("source_kind", "").strip().casefold() != "real":
            raise ValueError(
                f"Approved source {row.get('source_image_path')} is not a real training image."
            )
        if not row.get("source_image_id", "").strip():
            raise ValueError(
                f"Approved source {row.get('source_image_path')} has no source_image_id."
            )
        approved_records.append((row, approval))

    approved_records.sort(
        key=lambda item: (
            item[0].get("source_image_id", ""),
            item[0].get("source_image_path", "").casefold(),
        )
    )
    if len(approved_records) < source_limit:
        raise ValueError(
            f"Only {len(approved_records)} approved training sources are available; "
            f"--source-limit requests {source_limit}."
        )

    candidates: list[dict[str, Any]] = []
    checksum_sources: dict[str, str] = {}
    for row, approval in approved_records:
        source_relative, source_path = _normalized_relative(
            row["source_image_path"], raw_root, "source_image_path"
        )
        if source_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported approved image format: {source_path}")
        if not source_path.is_file():
            raise FileNotFoundError(f"Approved source image does not exist: {source_path}")
        detection_relative, detection_path = _normalized_relative(
            row["image_path"], dataset_root, "image_path"
        )
        if not detection_path.is_file():
            raise FileNotFoundError(
                f"Prepared training image does not exist: {detection_path}"
            )
        label_relative, label_path = _normalized_relative(
            row["label_path"], dataset_root, "label_path"
        )
        if Path(detection_relative).stem != Path(label_relative).stem:
            raise ValueError(
                f"Prepared image and label filenames do not match for {source_path}."
            )
        if not label_path.is_file():
            raise FileNotFoundError(
                f"Approved training image has no corresponding label: {label_path}"
            )
        details = inspect_image(source_path, checksum=True)
        if not details["is_valid"]:
            raise ValueError(
                f"Approved source image is unreadable: {source_path}: {details['error']}"
            )
        prepared_details = inspect_image(detection_path, checksum=False)
        if (
            not prepared_details["is_valid"]
            or prepared_details["image_width"] != details["image_width"]
            or prepared_details["image_height"] != details["image_height"]
        ):
            raise ValueError(
                f"Prepared training image is unreadable or has changed dimensions: "
                f"{detection_path}"
            )
        expected_checksum = row["checksum"].strip().lower()
        if details["checksum"] != expected_checksum:
            raise ValueError(f"Approved source checksum mismatch: {source_path}")
        yolo_boxes, label_errors = parse_yolo_text(
            label_path.read_text(encoding="utf-8"),
            class_names,
            int(details["image_width"]),
            int(details["image_height"]),
        )
        if label_errors:
            raise ValueError(
                f"Invalid prepared YOLO label {label_path}: {'; '.join(label_errors)}"
            )
        if row.get("box_count") and int(row["box_count"]) != len(yolo_boxes):
            raise ValueError(
                f"Prepared label count disagrees with manifest for {source_path}."
            )
        prior_source = checksum_sources.get(expected_checksum)
        if prior_source is not None:
            logger.info(
                "Excluding duplicate approved image %s; same checksum as %s.",
                source_relative,
                prior_source,
            )
            continue
        checksum_sources[expected_checksum] = source_relative
        species_value: Any = row.get("species")
        if isinstance(species_value, str) and species_value[:1] in {"[", "{"}:
            try:
                species_value = json.loads(species_value)
            except json.JSONDecodeError:
                pass
        candidates.append(
            {
                "row": row,
                "approval": approval,
                "source_relative_path": source_relative,
                "source_path": source_path,
                "source_checksum": expected_checksum,
                "source_dimensions": [
                    int(details["image_width"]),
                    int(details["image_height"]),
                ],
                "label_path": label_path,
                "label_relative_path": label_relative,
                "label_checksum": sha256_file(label_path),
                "detection_image_path": detection_path,
                "yolo_boxes": yolo_boxes,
                "class_names": class_names,
                "species": species_value,
            }
        )
    if len(candidates) < source_limit:
        raise ValueError(
            f"Only {len(candidates)} unique approved training images remain after "
            f"checksum deduplication; --source-limit requests {source_limit}."
        )

    candidates.sort(key=lambda candidate: candidate["row"]["source_image_id"])
    random.Random(seed).shuffle(candidates)
    selected = candidates[:source_limit]
    return (
        [candidate["source_path"] for candidate in selected],
        {
            str(candidate["source_path"]): candidate
            for candidate in selected
        },
        {
            "selection_seed": seed,
            "selection_algorithm": "python_random.Random.shuffle",
            "approved_unique_candidate_count": len(candidates),
            "source_limit": source_limit,
            "selected_sources": [
                {
                    "selection_order": index,
                    "source_image_id": candidate["row"]["source_image_id"],
                    "source_image_path": candidate["source_relative_path"],
                    "source_sha256": candidate["source_checksum"],
                    "dataset_split": candidate["row"]["split"],
                    "label_path": candidate["label_relative_path"],
                    "prepared_image_path": str(candidate["detection_image_path"]),
                    "label_sha256": candidate["label_checksum"],
                    "approval_line": candidate["approval"]["_approval_line"],
                }
                for index, candidate in enumerate(selected)
            ],
        },
    )


def _attach_coco_lineage(
    *,
    raw_root: Path,
    coco_path: Path,
    source_paths: list[Path],
    candidates_by_path: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if not coco_path.is_file():
        raise FileNotFoundError(f"COCO metadata does not exist: {coco_path}")
    try:
        document = json.loads(coco_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read COCO metadata {coco_path}: {error}") from error
    if not isinstance(document, dict) or not all(
        isinstance(document.get(field), list)
        for field in ("images", "annotations", "categories")
    ):
        raise ValueError(f"COCO metadata has an invalid images/annotations schema: {coco_path}")

    def relative_coco_path(file_name: str) -> str | None:
        normalized = file_name.replace("\\", "/").strip()
        if not normalized:
            return None
        windows_path = PureWindowsPath(normalized)
        candidate = Path(normalized)
        if candidate.is_absolute():
            try:
                return candidate.resolve().relative_to(raw_root).as_posix()
            except ValueError:
                return None
        if windows_path.drive or ".." in PurePosixPath(normalized).parts:
            return None
        return PurePosixPath(normalized).as_posix()

    normalized_images = [
        (image, relative_coco_path(image["file_name"]))
        for image in document["images"]
        if isinstance(image, dict) and isinstance(image.get("file_name"), str)
    ]
    matched_by_source: dict[str, dict[str, Any]] = {}
    selected_ids: set[int | str] = set()
    for source in source_paths:
        candidate = candidates_by_path[str(source)]
        relative = candidate["source_relative_path"]
        basename = PurePosixPath(relative).name.casefold()
        exact = [
            image
            for image, coco_relative in normalized_images
            if coco_relative is not None
            and coco_relative.casefold() == relative.casefold()
        ]
        if len(exact) > 1:
            raise ValueError(
                f"Multiple COCO image records exactly match approved source {relative}."
            )
        if exact:
            matched = exact[0]
        else:
            basename_matches = [
                image
                for image, coco_relative in normalized_images
                if coco_relative is not None
                and PurePosixPath(coco_relative).name.casefold() == basename
            ]
            if len(basename_matches) > 1:
                raise ValueError(
                    f"Ambiguous COCO basename for approved source {relative}."
                )
            if not basename_matches:
                continue
            matched = basename_matches[0]
        image_id = matched.get("id")
        if not isinstance(image_id, (int, str)) or isinstance(image_id, bool):
            raise ValueError(f"COCO image record for {relative} has no image ID.")
        if image_id in selected_ids:
            raise ValueError(
                f"Multiple approved sources map to the same COCO image ID {image_id!r}."
            )
        selected_ids.add(image_id)
        matched_by_source[str(source)] = matched

    selected_images = list(matched_by_source.values())
    matched_annotations = [
        annotation
        for annotation in document["annotations"]
        if isinstance(annotation, dict)
        and isinstance(annotation.get("image_id"), (int, str))
        and not isinstance(annotation.get("image_id"), bool)
        and annotation.get("image_id") in selected_ids
    ]
    image_index = {
        candidates_by_path[str(source)]["source_relative_path"]: {
            "image_width": candidates_by_path[str(source)]["source_dimensions"][0],
            "image_height": candidates_by_path[str(source)]["source_dimensions"][1],
            "dataset_split": "train",
        }
        for source in source_paths
        if str(source) in matched_by_source
    }
    coco_records: dict[str, Any] = {}
    if selected_images:
        coco_records, _ = parse_coco_annotations(
            raw_root,
            {
                "images": selected_images,
                "annotations": matched_annotations,
                "categories": document["categories"],
            },
            image_index=image_index,
        )
    categories = {
        category.get("id"): category.get("name")
        for category in document["categories"]
        if isinstance(category, dict)
        and isinstance(category.get("id"), (int, str))
        and not isinstance(category.get("id"), bool)
    }
    results: dict[str, dict[str, Any]] = {}
    for source in source_paths:
        candidate = candidates_by_path[str(source)]
        relative = candidate["source_relative_path"]
        record = coco_records.get(relative)
        has_coco_image = str(source) in matched_by_source
        if has_coco_image and record is None:
            raise ValueError(
                f"COCO parser could not resolve approved source {relative}."
            )
        coco_boxes = record.boxes if record is not None else []
        if record is not None and record.errors:
            raise ValueError(
                f"COCO annotations for {relative} are invalid: {'; '.join(record.errors)}"
            )
        coco_class_names = sorted((box.class_name for box in coco_boxes), key=str.casefold)
        label_class_names = sorted(
            (box.class_name for box in candidate["yolo_boxes"]),
            key=str.casefold,
        )
        if record is not None and coco_class_names != label_class_names:
            raise ValueError(
                f"COCO annotations and YOLO labels disagree for {relative}."
            )
        source_annotations: list[dict[str, Any]] = []
        yolo_class_ids = {
            class_name: class_id
            for class_id, class_name in enumerate(candidate["class_names"])
        }
        source_boxes = (
            [
                (
                    box.source_annotation_id,
                    box.class_name,
                    box.source_class_id,
                    box.source_bbox_xywh,
                    box.bbox_xyxy,
                )
                for box in coco_boxes
            ]
            if record is not None
            else [
                (
                    None,
                    box.class_name,
                    None,
                    None,
                    box.bbox_xyxy,
                )
                for box in candidate["yolo_boxes"]
            ]
        )
        for annotation_id, class_name, category_id, bbox_xywh, bbox_xyxy in source_boxes:
            source_annotations.append(
                {
                    "source_annotation_id": annotation_id,
                    "class_name": class_name,
                    "source_class_id": category_id,
                    "yolo_class_id": yolo_class_ids.get(class_name),
                    "source_bbox_xywh": (
                        list(bbox_xywh) if bbox_xywh is not None else None
                    ),
                    "bbox_xyxy": list(bbox_xyxy),
                }
            )
        original_image = (
            matched_by_source.get(str(source), {}).get("id")
            if has_coco_image
            else None
        )
        results[str(source)] = {
            "source_image_id": str(candidate["row"]["source_image_id"]),
            "source_image_absolute_path": str(source),
            "source_dataset_root": str(raw_root),
            "image_path": relative,
            "checksum": candidate["source_checksum"],
            "species": candidate["species"]
            or sorted({annotation["class_name"] for annotation in source_annotations}),
            "domain": "unknown",
            "dataset_split": "train",
            "manual_daytime_approval": True,
            "label_path": str(candidate["label_path"]),
            "label_relative_path": candidate["label_relative_path"],
            "label_checksum": candidate["label_checksum"],
            "source_dimensions": candidate["source_dimensions"],
            "original_coco_image_id": original_image,
            "original_coco_annotation_ids": [
                annotation["source_annotation_id"]
                for annotation in source_annotations
                if annotation["source_annotation_id"] is not None
            ],
            "source_annotations": source_annotations,
            "source_class_ids": [
                {
                    "class_name": annotation["class_name"],
                    "coco_category_id": annotation["source_class_id"],
                    "yolo_class_id": annotation["yolo_class_id"],
                    "category_name": categories.get(
                        annotation["source_class_id"]
                    ),
                }
                for annotation in source_annotations
            ],
            "coco_lineage_available": has_coco_image,
            "annotation_transfer_status": "pending_visual_review",
            "annotation_review_status": "pending",
            "daytime_source_approval": {
                "manually_approved": True,
                "approval_manifest_row": candidate["approval"]["_approval_line"],
                "approved_by": candidate["approval"].get("approved_by"),
                "approved_at": candidate["approval"].get("approved_at"),
                "review_notes": candidate["approval"].get("review_notes"),
            },
        }
    return results


def _write_selection_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _resolve_simulation_effects(
    args: argparse.Namespace,
    generation_config: dict[str, Any],
) -> tuple[list[str], list[dict[str, float]], dict[str, float], float, float]:
    sim_cfg = generation_config.get("simulation", {})
    if not isinstance(sim_cfg, dict):
        sim_cfg = {}
    raw_limits = sim_cfg.get("intensity_limits", {})
    intensity_limits = (
        {str(k).strip().lower(): float(v) for k, v in raw_limits.items()}
        if isinstance(raw_limits, dict)
        else {}
    )
    safeguards = sim_cfg.get("safeguards", {})
    min_mean_luma = float(safeguards.get("min_mean_luma", 18.0)) if isinstance(safeguards, dict) else 18.0
    min_std_luma = float(safeguards.get("min_std_luma", 6.0)) if isinstance(safeguards, dict) else 6.0

    explicit_extras = {
        "gamma_adjustment": getattr(args, "gamma_intensity", None),
        "sensor_noise": getattr(args, "noise_intensity", None),
        "spatial_illumination": getattr(args, "spatial_intensity", None),
        "vignette": getattr(args, "vignette_intensity", None),
    }
    active_extras = {k: float(v) for k, v in explicit_extras.items() if v is not None}
    sim_preset = getattr(args, "sim_preset", None)

    if sim_preset and (args.intensity or active_extras):
        raise ValueError(
            "Cannot combine --sim-preset with explicit --intensity or effect-specific flags."
        )

    if sim_preset:
        presets = sim_cfg.get("presets", {})
        preset_map = presets.get(sim_preset) if isinstance(presets, dict) else None
        if not isinstance(preset_map, dict) or not preset_map:
            raise ConfigError(f"Simulation preset {sim_preset!r} is missing in generation.yaml.")
        variant = {str(k).strip().lower(): float(v) for k, v in preset_map.items()}
        conditions = list(variant.keys())
        variants = [variant]
    elif active_extras:
        if args.intensity and len(args.intensity) > 1:
            raise ValueError(
                "Repeatable --intensity variants cannot be combined with single-value effect flags."
            )
        variant: dict[str, float] = {}
        if args.intensity:
            variant["low_illumination"] = float(args.intensity[0])
        variant.update(active_extras)
        conditions = list(variant.keys())
        variants = [variant]
    else:
        intensities = args.intensity or [0.5]
        if len(set(intensities)) != len(intensities):
            raise ValueError("Simulation --intensity values must be unique.")
        conditions = ["low_illumination"]
        variants = [{"low_illumination": float(intensity)} for intensity in intensities]

    for variant in variants:
        for name, val in variant.items():
            max_limit = intensity_limits.get(name, 1.0)
            if not 0.0 <= val <= max_limit:
                raise ValueError(
                    f"Simulation {name} intensity {val} must be in [0, {max_limit}]."
                )

    return conditions, variants, intensity_limits, min_mean_luma, min_std_luma


def _run_simulation(
    args: argparse.Namespace,
    profile: dict[str, Any],
    output_format: str,
    generation_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if (
        args.checkpoint
        or args.model_config
        or args.device
        or args.amp is not None
        or args.resolution is not None
        or args.species
        or args.input
        or args.source_manifest
        or args.continue_on_error
        or args.no_resume
    ):
        raise ValueError(
            "Simulation mode does not accept CycleGAN input/checkpoint/model/device/"
            "AMP/resolution/source-manifest/species or resume/error-policy options."
        )
    if args.condition or args.condition_intensity:
        raise ValueError(
            "Use --intensity in simulation mode; --condition options are for CycleGAN post-effects."
        )
    if not args.dataset_root or not args.raw_root or not args.approval_manifest:
        raise ValueError(
            "Simulation mode requires --dataset-root, --raw-root, and --approval-manifest."
        )
    if args.source_limit is None:
        raise ValueError("Simulation mode requires --source-limit.")
    (
        conditions,
        condition_variants,
        intensity_limits,
        min_mean_luma,
        min_std_luma,
    ) = _resolve_simulation_effects(args, generation_config or {})
    seed = profile["project"]["seed"] if args.seed is None else args.seed
    if seed < 0:
        raise ValueError("--seed must be non-negative.")

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    dataset_manifest = (
        Path(args.dataset_manifest).expanduser().resolve()
        if args.dataset_manifest
        else dataset_root / "manifest.csv"
    )
    raw_root = Path(args.raw_root).expanduser().resolve()
    approval_manifest = Path(args.approval_manifest).expanduser().resolve()
    coco_path = (
        Path(args.coco_json).expanduser().resolve()
        if args.coco_json
        else raw_root / "ena24.json"
    )
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else Path(profile["paths"]["synthetic"]).expanduser().resolve()
        / "ena24_lowlight_sim_v1"
    )
    if output_dir.exists():
        raise FileExistsError(
            f"Simulation output directory already exists: {output_dir}. "
            "Choose a new versioned output directory."
        )
    for protected_root in (dataset_root, raw_root):
        try:
            output_dir.relative_to(protected_root)
        except ValueError:
            continue
        raise ValueError(
            f"Simulation output must be outside source dataset root: {protected_root}"
        )

    source_paths, candidate_records, selection_report = _read_simulation_sources(
        dataset_root=dataset_root,
        dataset_manifest=dataset_manifest,
        raw_root=raw_root,
        approval_manifest=approval_manifest,
        source_limit=args.source_limit,
        seed=seed,
    )
    source_metadata = _attach_coco_lineage(
        raw_root=raw_root,
        coco_path=coco_path,
        source_paths=source_paths,
        candidates_by_path=candidate_records,
    )
    for metadata in source_metadata.values():
        metadata["selection_seed"] = seed
    batch_generator = BatchImageGenerator(
        None,
        output_dir,
        output_format=output_format,
        condition_manager=ConditionManager(intensity_limits=intensity_limits),
        mode="simulation",
    )
    try:
        result = batch_generator.generate(
            raw_root,
            source_metadata_by_path=source_metadata,
            conditions=conditions,
            condition_variants=condition_variants,
            source_paths=source_paths,
            seed=seed,
            resume=False,
            min_mean_luma=min_mean_luma,
            min_std_luma=min_std_luma,
        )
    finally:
        selection_report.update(
            {
                "dataset_manifest": str(dataset_manifest),
                "raw_root": str(raw_root),
                "approval_manifest": str(approval_manifest),
                "approval_manifest_sha256": sha256_file(approval_manifest),
                "dataset_manifest_sha256": sha256_file(dataset_manifest),
                "coco_json": str(coco_path),
                "output_dir": str(output_dir),
                "conditions": conditions,
                "condition_variants": condition_variants,
                "intensity_limits": intensity_limits,
                "seed": seed,
                "transformation_method": "simulated_low_light",
                "source_checkpoint": None,
                "model_type": "pixel_simulation",
            }
        )
        _write_selection_report(
            output_dir / "reports" / "source_selection.json",
            selection_report,
        )
    return result


def _read_source_metadata(manifest_path: Path) -> dict[str, dict[str, Any]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Source manifest does not exist: {manifest_path}")
    source_root = manifest_path.parent.resolve()
    metadata_by_path: dict[str, dict[str, Any]] = {}
    with manifest_path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            image_path = row.get("cyclegan_image_path")
            if (
                not image_path
                or row.get("dataset_split", "").strip().lower() != "train"
                or row.get("domain", "").strip().lower() != "day"
            ):
                continue
            cycle_image = (source_root / image_path).resolve()
            try:
                cycle_image.relative_to(source_root)
            except ValueError as error:
                raise ValueError(
                    f"Source manifest image path escapes its directory: {image_path}"
                ) from error
            if not row.get("source_image_absolute_path") or not row.get(
                "source_image_id"
            ) or not row.get("source_dataset_root") or not row.get("checksum"):
                raise ValueError(
                    "Source manifest is missing annotation provenance fields. "
                    "Re-run dataset preparation with the current pipeline."
                )
            original_root = Path(row["source_dataset_root"]).expanduser().resolve()
            original_path = Path(
                row["source_image_absolute_path"]
            ).expanduser().resolve()
            try:
                original_path.relative_to(original_root)
            except ValueError as error:
                raise ValueError(
                    "Source manifest original image path escapes its dataset root: "
                    f"{original_path}"
                ) from error
            if not original_path.is_file():
                raise FileNotFoundError(
                    f"Original source image is missing: {original_path}"
                )
            checksum = row["checksum"].strip().lower()
            if len(checksum) != 64:
                raise ValueError(
                    f"Invalid source image SHA-256 in manifest: {row.get('image_path')}"
                )
            try:
                int(checksum, 16)
            except ValueError as error:
                raise ValueError(
                    f"Invalid source image SHA-256 in manifest: {row.get('image_path')}"
                ) from error
            row["source_image_absolute_path"] = str(original_path)
            row["source_dataset_root"] = str(original_root)
            row["checksum"] = checksum
            species = row.get("species")
            if isinstance(species, str) and species[:1] in {"[", "{"}:
                try:
                    species = json.loads(species)
                except json.JSONDecodeError:
                    pass
            row["species"] = species
            metadata_by_path[str(cycle_image)] = row
    if not metadata_by_path:
        raise ValueError(
            "Source manifest contains no daytime training images for generation."
        )
    return metadata_by_path


def run(args: argparse.Namespace) -> dict[str, Any]:
    profile = load_config(args.profile)
    generation_yaml = _read_yaml(PROJECT_ROOT / "configs" / "generation.yaml")
    generation_config = generation_yaml.get("generation")
    if not isinstance(generation_config, dict):
        raise ConfigError("generation.yaml must contain a generation mapping.")

    output_format = args.format or generation_config.get("output_format", "jpg")
    if output_format not in {"jpg", "jpeg", "png", "webp"}:
        raise ConfigError("generation.output_format must be jpg/jpeg/png/webp.")
    if args.mode == "simulation":
        return _run_simulation(
            args,
            profile,
            output_format,
            generation_config,
        )
    if not args.input:
        raise ValueError("CycleGAN mode requires an input image or directory.")
    if not args.checkpoint:
        raise ValueError("CycleGAN mode requires --checkpoint.")

    from src.generation.image_generator import ImageGenerator

    cycle_path = (
        Path(args.model_config).expanduser().resolve()
        if args.model_config
        else PROJECT_ROOT / "configs" / "cyclegan.yaml"
    )
    cycle_yaml = _read_yaml(cycle_path)
    base_model = cycle_yaml.get("model")
    if not isinstance(base_model, dict):
        raise ConfigError("CycleGAN model configuration must be a mapping.")
    profile_cycle = profile.get("cyclegan", {})
    if not isinstance(profile_cycle, dict):
        raise ConfigError("cyclegan profile settings must be a mapping.")
    profile_model = profile_cycle.get("model", {})
    if not isinstance(profile_model, dict):
        raise ConfigError("cyclegan.model profile settings must be a mapping.")
    model_config = {**base_model, **profile_model}
    if args.model_config:
        model_config.update(base_model)

    resolution = (
        profile["data"]["image_size"]
        if args.resolution is None
        else args.resolution
    )
    if resolution < 16 or resolution % 4:
        raise ValueError("resolution must be at least 16 and divisible by 4.")
    condition_settings = _parse_intensities(args.condition_intensity, args.condition)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    image_generator = ImageGenerator.from_checkpoint(
        checkpoint_path,
        model_config=model_config,
        resolution=resolution,
        resize_mode=profile["preprocessing"]["resize_mode"],
        device=args.device or profile["runtime"]["device"],
        amp=profile["training"]["amp"] if args.amp is None else args.amp,
        precision=profile["training"]["precision"],
    )
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else Path(profile["paths"]["synthetic"]).expanduser().resolve()
    )
    batch_generator = BatchImageGenerator(
        image_generator,
        output_dir,
        output_format=output_format,
        condition_manager=ConditionManager(),
    )
    source_metadata = (
        _read_source_metadata(Path(args.source_manifest).expanduser().resolve())
        if args.source_manifest
        else None
    )
    result = batch_generator.generate(
        args.input,
        species=args.species,
        source_metadata_by_path=source_metadata,
        conditions=args.condition,
        condition_settings=condition_settings,
        seed=profile["project"]["seed"] if args.seed is None else args.seed,
        resume=not args.no_resume and bool(generation_config.get("resume", True)),
        continue_on_error=args.continue_on_error,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        result = run(args)
    except (
        ConfigError,
        FileNotFoundError,
        OSError,
        ValueError,
        RuntimeError,
        FloatingPointError,
    ) as error:
        logger.error("%s", error)
        return 2
    logger.info(
        "Generation complete: generated=%d skipped=%d failed=%d manifest=%s",
        result["generated_count"],
        result["skipped_count"],
        result["failed_count"],
        result["manifest"],
    )
    return 0 if result["failed_count"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
