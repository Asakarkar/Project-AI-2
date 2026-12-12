"""Memory-efficient image validation and filesystem metadata collection."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: Path, *, checksum: bool = True) -> dict[str, Any]:
    result: dict[str, Any] = {
        "image_width": None,
        "image_height": None,
        "file_size": None,
        "checksum": None,
        "capture_timestamp": None,
        "camera_id": None,
        "is_valid": False,
        "error": None,
    }
    try:
        result["file_size"] = path.stat().st_size
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            result["image_width"], result["image_height"] = image.size
            exif = image.getexif()
            result["capture_timestamp"] = (
                exif.get(36867) or exif.get(36868) or exif.get(306)
            )
            result["camera_id"] = exif.get(42033)
        result["is_valid"] = True
        if checksum:
            result["checksum"] = sha256_file(path)
    except (
        OSError,
        ValueError,
        SyntaxError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
    ) as error:
        result["error"] = str(error)
    return result
