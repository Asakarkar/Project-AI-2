"""COCO detection annotations normalized to pixel-space XYXY boxes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from src.annotations.box_validator import coco_xywh_to_xyxy
from src.annotations.types import ImageAnnotations, ObjectAnnotation
from src.data.adapters.coco_adapter import is_coco_document, read_coco_document
from src.data.image_metadata import SUPPORTED_IMAGE_SUFFIXES, inspect_image


def _relative_image_key(root: Path, file_name: str) -> str:
    normalized_name = file_name.replace("\\", "/").strip()
    if not normalized_name:
        raise ValueError("COCO image reference must not be empty.")
    relative = PurePosixPath(normalized_name)
    windows_path = PureWindowsPath(normalized_name)
    if relative.is_absolute() or windows_path.is_absolute():
        candidate = Path(normalized_name).resolve()
    elif windows_path.drive:
        raise ValueError(
            f"COCO image reference escapes dataset root: {file_name!r}"
        )
    else:
        candidate = (root / Path(*relative.parts)).resolve()
    try:
        return candidate.relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(
            f"COCO image reference escapes dataset root: {file_name!r}"
        ) from error


def _image_index(
    root: Path,
    image_index: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Mapping[str, Any]]:
    if image_index is not None:
        return {
            _relative_image_key(root, path): record
            for path, record in image_index.items()
        }

    discovered: dict[str, Mapping[str, Any]] = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            continue
        relative = path.relative_to(root).as_posix()
        details = inspect_image(path, checksum=False)
        discovered[relative] = details
    return discovered


def _resolve_image_key(
    root: Path,
    file_name: str,
    image_index: Mapping[str, Mapping[str, Any]],
    basename_index: Mapping[str, list[str]],
) -> str:
    requested = _relative_image_key(root, file_name)
    if requested in image_index:
        return requested

    matches = basename_index.get(PurePosixPath(requested).name.casefold(), [])
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous COCO image basename {PurePosixPath(requested).name!r}: "
            f"{', '.join(sorted(matches))}"
        )
    return requested


def parse_coco_annotations(
    root: str | Path,
    document: dict[str, Any] | None = None,
    annotation_file: str | Path | None = None,
    *,
    image_index: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, ImageAnnotations], list[str]]:
    """Load COCO boxes and return per-image records plus non-fatal parse issues."""
    root_path = Path(root).expanduser().resolve()
    if document is None:
        if annotation_file is None:
            raise ValueError("A COCO document or annotation_file is required.")
        document = read_coco_document(Path(annotation_file))
    if not is_coco_document(document):
        raise ValueError("COCO document must contain images, annotations, and categories.")

    categories = {
        category["id"]: category["name"]
        for category in document["categories"]
    }
    indexed_images = _image_index(root_path, image_index)
    basename_index: dict[str, list[str]] = defaultdict(list)
    for path in indexed_images:
        basename_index[PurePosixPath(path).name.casefold()].append(path)

    results: dict[str, ImageAnnotations] = {}
    image_id_to_key: dict[int | str, str] = {}
    errors: list[str] = []
    for image in document["images"]:
        try:
            key = _resolve_image_key(
                root_path,
                image["file_name"],
                indexed_images,
                basename_index,
            )
        except ValueError as error:
            errors.append(str(error))
            continue
        actual_image = indexed_images.get(key)
        if actual_image is None:
            errors.append(
                f"COCO image reference does not exist: {image['file_name']}"
            )
        if key in results:
            errors.append(f"Duplicate COCO image file reference: {key}")
            continue
        width, height = image.get("width"), image.get("height")
        if (
            not isinstance(width, int)
            or isinstance(width, bool)
            or not isinstance(height, int)
            or isinstance(height, bool)
            or width <= 0
            or height <= 0
        ):
            errors.append(f"COCO image {key} has invalid width/height metadata.")
            continue
        results[key] = ImageAnnotations(
            image_path=key,
            width=width,
            height=height,
            annotation_present=True,
            annotation_format="coco",
            dataset_split=image.get("split"),
            source_image_id=image["id"],
        )
        image_record = results[key]
        if actual_image is not None:
            actual_width = actual_image.get("image_width")
            actual_height = actual_image.get("image_height")
            if (
                not isinstance(actual_width, int)
                or isinstance(actual_width, bool)
                or not isinstance(actual_height, int)
                or isinstance(actual_height, bool)
                or actual_width <= 0
                or actual_height <= 0
            ):
                image_record.errors.append(
                    f"Could not verify actual dimensions for COCO image {key}."
                )
            else:
                if (width, height) != (actual_width, actual_height):
                    image_record.errors.append(
                        "COCO metadata image dimensions "
                        f"{width}x{height} do not match actual image dimensions "
                        f"{actual_width}x{actual_height}."
                    )
                image_record.width = actual_width
                image_record.height = actual_height
                image_record.dataset_split = (
                    actual_image.get("dataset_split") or image_record.dataset_split
                )
        image_id = image["id"]
        if image_id in image_id_to_key:
            errors.append(f"Duplicate COCO image ID: {image_id!r}")
        image_id_to_key[image_id] = key

    for annotation in document["annotations"]:
        image_id = annotation["image_id"]
        key = image_id_to_key.get(image_id)
        if key is None:
            errors.append(
                f"COCO annotation {annotation.get('id')!r} references unknown image ID {image_id!r}."
            )
            continue
        category_id = annotation["category_id"]
        class_name = categories.get(category_id)
        if class_name is None:
            errors.append(
                f"COCO annotation {annotation.get('id')!r} references unknown category ID {category_id!r}."
            )
            continue
        image_record = results[key]
        try:
            source_bbox = annotation.get("bbox", [])
            bbox = coco_xywh_to_xyxy(
                source_bbox,
                image_record.width,
                image_record.height,
            )
        except (TypeError, ValueError) as error:
            image_record.errors.append(
                f"COCO annotation {annotation.get('id')!r}: {error}"
            )
            continue
        image_record.boxes.append(
            ObjectAnnotation(
                class_name=class_name,
                bbox_xyxy=bbox,
                source_class_id=category_id,
                source_bbox_xywh=(
                    float(source_bbox[0]),
                    float(source_bbox[1]),
                    float(source_bbox[2]),
                    float(source_bbox[3]),
                ),
                source_annotation_id=annotation.get("id"),
            )
        )
    return results, errors
