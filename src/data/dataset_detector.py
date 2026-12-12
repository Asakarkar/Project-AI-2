"""Heuristic dataset organization detector; it never rearranges source files."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Iterable

import yaml

from src.data.adapters.base_adapter import DatasetStructure
from src.data.adapters.coco_adapter import is_coco_document

logger = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
SPLIT_NAMES = {"train", "training", "val", "valid", "validation", "test"}
DAY_NAMES = {"day", "daytime", "diurnal"}
NIGHT_NAMES = {"night", "nighttime", "nocturnal"}
ANNOTATION_DIR_NAMES = {"labels", "annotations", "annotation", "annots"}
METADATA_SUFFIXES = {".csv", ".json", ".yaml", ".yml"}


def _is_image(name: str) -> bool:
    return PurePosixPath(name.replace("\\", "/")).suffix.lower() in IMAGE_SUFFIXES


def _relative_names(root: Path) -> list[str]:
    names = []
    for path in root.rglob("*"):
        if path.is_file() and path.name != ".archive_extract.json":
            try:
                names.append(path.relative_to(root).as_posix())
            except ValueError:
                logger.warning("Skipping path outside dataset root: %s", path)
    return sorted(names)


def _find_coco_file(root: Path, metadata_files: list[str]) -> str | None:
    for relative in metadata_files:
        if Path(relative).suffix.lower() != ".json":
            continue
        try:
            with (root / Path(relative)).open("r", encoding="utf-8") as file:
                document = json.load(file)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if is_coco_document(document):
            return relative
    return None


def is_yolo_config(document: object) -> bool:
    if not isinstance(document, dict):
        return False
    names = document.get("names")
    has_class_names = isinstance(names, (list, dict)) or (
        isinstance(document.get("nc"), int)
        and not isinstance(document.get("nc"), bool)
    )
    return has_class_names and any(
        key in document for key in ("train", "val", "test", "path")
    )


def _detect_yolo(
    names: list[str], root: Path | None = None
) -> tuple[bool, list[str]]:
    image_names = [name for name in names if _is_image(name)]
    txt_files = {Path(name).with_suffix(".txt").as_posix().lower() for name in names}
    label_dirs = sorted(
        {
            str(PurePosixPath(name).parent)
            for name in names
            if Path(name).suffix.lower() == ".txt"
            and any(
                part.lower() in ANNOTATION_DIR_NAMES
                for part in PurePosixPath(name).parts[:-1]
            )
        }
    )
    matched = 0
    for image_name in image_names:
        path = PurePosixPath(image_name)
        parts = list(path.parts)
        lower = [part.lower() for part in parts]
        if "images" in lower:
            parts[lower.index("images")] = "labels"
            expected = PurePosixPath(*parts).with_suffix(".txt").as_posix().lower()
        else:
            expected = path.with_suffix(".txt").as_posix().lower()
        if expected in txt_files or path.with_suffix(".txt").as_posix().lower() in txt_files:
            matched += 1
    has_yolo_yaml = False
    if root is not None:
        for name in names:
            if Path(name).name.lower() not in {"data.yaml", "dataset.yaml"}:
                continue
            try:
                with (root / name).open("r", encoding="utf-8") as file:
                    has_yolo_yaml = is_yolo_config(yaml.safe_load(file))
            except (OSError, yaml.YAMLError, UnicodeError):
                has_yolo_yaml = False
            if has_yolo_yaml:
                break
    has_images_directory = any(
        part.lower() == "images"
        for name in image_names
        for part in PurePosixPath(name).parts[:-1]
    )
    return bool(
        (label_dirs and (matched or has_yolo_yaml))
        or (has_yolo_yaml and has_images_directory)
    ), label_dirs


def _classification_labels(image_names: list[str]) -> list[str]:
    categories: dict[str, set[str]] = defaultdict(set)
    structural = SPLIT_NAMES | DAY_NAMES | NIGHT_NAMES | ANNOTATION_DIR_NAMES
    for name in image_names:
        parts = PurePosixPath(name).parts[:-1]
        filtered = [part for part in parts if part.lower() not in structural]
        for index, part in enumerate(filtered):
            if index < len(filtered) - 1 or len(filtered) == 1:
                parent = "/".join(filtered[:index])
                categories[parent].add(part)
    candidates = [
        labels for labels in categories.values()
        if len(labels) >= 2 and not all(label.lower() in structural for label in labels)
    ]
    return sorted(max(candidates, key=len)) if candidates else []


def detect_dataset(root: str | Path) -> DatasetStructure:
    """Inspect an extracted directory and return a conservative format guess."""
    dataset_root = Path(root).expanduser().resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset input directory does not exist: {dataset_root}")
    names = _relative_names(dataset_root)
    return detect_dataset_paths(names, root=dataset_root)


def detect_dataset_paths(
    relative_paths: Iterable[str],
    *,
    root: Path | None = None,
) -> DatasetStructure:
    """Detect structure from relative file names, including ZIP member names."""
    names = sorted(
        name.replace("\\", "/")
        for name in relative_paths
        if name and not name.endswith("/")
    )
    names = sorted(
        name[2:] if name.startswith("./") else name
        for name in names
    )
    image_names = [name for name in names if _is_image(name)]
    metadata_files = [
        name for name in names if Path(name).suffix.lower() in METADATA_SUFFIXES
    ]
    directories = {str(PurePosixPath(name).parent) for name in image_names}
    annotation_directories = sorted(
        {
            str(PurePosixPath(name).parent)
            for name in names
            if Path(name).suffix.lower() in {".txt", ".json", ".xml"}
            and any(
                part.lower() in ANNOTATION_DIR_NAMES
                for part in PurePosixPath(name).parts[:-1]
            )
        }
    )
    split_names = sorted(
        {
            part.lower()
            for name in image_names
            for part in PurePosixPath(name).parts[:-1]
            if part.lower() in SPLIT_NAMES
        }
    )
    domain_names = sorted(
        {
            "day" if part.lower() in DAY_NAMES else "night"
            for name in image_names
            for part in PurePosixPath(name).parts[:-1]
            if part.lower() in DAY_NAMES | NIGHT_NAMES
        }
    )
    top_level = sorted({PurePosixPath(name).parts[0] for name in names})
    notes: list[str] = []
    coco_file = _find_coco_file(root, metadata_files) if root else None
    yolo_detected, yolo_dirs = _detect_yolo(names, root)

    if coco_file:
        dataset_format, annotation_format, confidence = "coco_detection", "coco", "high"
        if coco_file not in metadata_files:
            metadata_files.append(coco_file)
        annotation_directories.append(str(PurePosixPath(coco_file).parent))
    elif yolo_detected:
        dataset_format, annotation_format, confidence = "yolo_detection", "yolo", "high"
        annotation_directories = sorted(set(annotation_directories + yolo_dirs))
    else:
        species = _classification_labels(image_names)
        if domain_names and not species:
            dataset_format, confidence = "classification_domain", "medium"
            notes.append("Day/night folders detected; species labels were not confident.")
        elif species:
            dataset_format, confidence = "classification_species", "medium"
        elif image_names:
            dataset_format, confidence = "custom_images", "low"
            notes.append(
                "Images were found, but no recognized class, domain, or annotation layout was detected."
            )
        else:
            dataset_format, confidence = "unknown", "low"
            notes.append("No supported JPG, JPEG, PNG, or WebP images were found.")
        annotation_format = None

    if metadata_files and not coco_file:
        notes.append("Metadata files were found; inspect their schemas before using them.")
    if len(image_names) == 0:
        notes.append("An empty dataset cannot be assigned a confident adapter.")

    species_labels = _classification_labels(image_names)
    if coco_file and root:
        try:
            with (root / Path(coco_file)).open("r", encoding="utf-8") as file:
                document = json.load(file)
            species_labels = sorted(
                {
                    category["name"]
                    for category in document["categories"]
                    if isinstance(category.get("name"), str)
                }
            )
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            notes.append("COCO categories could not be enumerated.")

    if dataset_format == "yolo_detection" and root:
        for relative in names:
            if Path(relative).name.lower() not in {"data.yaml", "dataset.yaml"}:
                continue
            try:
                with (root / relative).open("r", encoding="utf-8") as file:
                    document = yaml.safe_load(file)
            except (OSError, yaml.YAMLError, UnicodeError):
                notes.append(f"Could not inspect YOLO class names in {relative}.")
                continue
            class_names = document.get("names") if isinstance(document, dict) else None
            if isinstance(class_names, list):
                species_labels = [str(name) for name in class_names]
            elif isinstance(class_names, dict):
                try:
                    species_labels = [
                        str(name)
                        for _, name in sorted(
                            class_names.items(), key=lambda item: int(item[0])
                        )
                    ]
                except (TypeError, ValueError):
                    notes.append(f"YOLO class names in {relative} have non-numeric IDs.")
            break
    elif dataset_format == "yolo_detection":
        species_labels = []
    return DatasetStructure(
        dataset_format=dataset_format,
        confidence=confidence,
        image_count=len(image_names),
        image_directories=sorted(directories),
        annotation_directories=sorted(set(annotation_directories)),
        metadata_files=sorted(metadata_files),
        annotation_format=annotation_format,
        species_labels=species_labels,
        domain_labels=domain_names,
        splits=split_names,
        top_level_entries=top_level,
        notes=notes,
    )
