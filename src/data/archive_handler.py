"""Inspection and safe extraction for manually supplied ZIP archives."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import stat
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable

logger = logging.getLogger(__name__)
ProgressCallback = Callable[[int, int, str], None]


class ArchiveError(ValueError):
    """Raised when an archive is invalid or cannot be safely extracted."""


@dataclass(frozen=True)
class ArchiveInfo:
    path: str
    file_count: int
    total_uncompressed_bytes: int
    total_compressed_bytes: int
    image_count: int
    entries: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _validate_member_name(name: str) -> PurePosixPath:
    normalized = name.replace("\\", "/")
    posix_path = PurePosixPath(normalized)
    windows_path = PureWindowsPath(name)
    reserved_names = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{index}" for index in range(1, 10)),
        *(f"LPT{index}" for index in range(1, 10)),
    }
    if (
        not normalized
        or "\x00" in normalized
        or posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or not posix_path.parts
        or any(part in {"..", ""} for part in posix_path.parts)
        or any(
            ":" in part
            or part.endswith((".", " "))
            or any(character in '<>:"|?*' for character in part)
            or part.split(".", 1)[0].upper() in reserved_names
            for part in posix_path.parts
        )
    ):
        raise ArchiveError(f"Unsafe archive member path: {name!r}")
    return posix_path


def _archive_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_archive(zip_path: str | Path) -> ArchiveInfo:
    """Validate ZIP structure and report member counts and compressed sizes."""
    path = Path(zip_path)
    if not path.is_file():
        raise ArchiveError(f"ZIP archive does not exist or is not a file: {path}")
    if not zipfile.is_zipfile(path):
        raise ArchiveError(f"File is not a valid ZIP archive: {path}")

    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            for info in infos:
                if info.is_dir() and info.filename.replace("\\", "/") in {".", "./"}:
                    continue
                _validate_member_name(info.filename.rstrip("/"))
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ArchiveError(
                        f"Symbolic links are not allowed in ZIP archives: {info.filename}"
                    )
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ArchiveError(f"Corrupted ZIP member: {bad_member}")
    except (OSError, zipfile.BadZipFile, EOFError, RuntimeError) as error:
        raise ArchiveError(f"Cannot inspect ZIP archive {path}: {error}") from error

    files = [info for info in infos if not info.is_dir()]
    names = [info.filename for info in files]
    return ArchiveInfo(
        path=str(path.resolve()),
        file_count=len(files),
        total_uncompressed_bytes=sum(info.file_size for info in files),
        total_compressed_bytes=sum(info.compress_size for info in files),
        image_count=sum(Path(name).suffix.lower() in IMAGE_SUFFIXES for name in names),
        entries=names,
    )


def extract_archive(
    zip_path: str | Path,
    output_dir: str | Path,
    *,
    progress: ProgressCallback | None = None,
) -> Path:
    """Safely extract an archive into a new directory without replacing data.

    A completed extraction is reused when the archive SHA-256 matches its
    extraction marker. Existing unrelated directories are never overwritten.
    """
    archive_path = Path(zip_path)
    if not archive_path.is_file():
        raise ArchiveError(f"ZIP archive does not exist or is not a file: {archive_path}")
    destination = Path(output_dir).expanduser().resolve()
    fingerprint = _archive_fingerprint(archive_path)
    marker_name = ".archive_extract.json"

    remove_empty_destination = False
    if destination.exists():
        marker_path = destination / marker_name
        if marker_path.is_file():
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                marker = {}
            if marker.get("sha256") == fingerprint:
                logger.info("Reusing existing extraction at %s", destination)
                return destination
        if any(destination.iterdir()):
            raise ArchiveError(
                f"Extraction destination is not empty and does not match this archive: {destination}"
            )
        remove_empty_destination = True

    info = inspect_archive(archive_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        normalized_names: set[str] = set()
        for item in archive.infolist():
            if item.is_dir():
                continue
            member_path = _validate_member_name(item.filename)
            normalized = member_path.as_posix().casefold()
            if normalized == marker_name.casefold():
                raise ArchiveError(
                    f"Archive contains reserved extraction marker path: {item.filename}"
                )
            if normalized in normalized_names:
                raise ArchiveError(
                    f"Archive contains duplicate member paths: {item.filename}"
                )
            normalized_names.add(normalized)
        with tempfile.TemporaryDirectory(
            prefix=f".{destination.name}.extract-",
            dir=destination.parent,
        ) as temporary:
            temp_root = Path(temporary).resolve()
            file_infos = [item for item in archive.infolist() if not item.is_dir()]
            for index, item in enumerate(file_infos, start=1):
                member_path = _validate_member_name(item.filename)
                target = (temp_root / Path(*member_path.parts)).resolve()
                try:
                    target.relative_to(temp_root)
                except ValueError as error:
                    raise ArchiveError(
                        f"Archive member escapes extraction directory: {item.filename}"
                    ) from error
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item, "r") as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                if progress is not None:
                    progress(index, len(file_infos), item.filename)

            marker_path = temp_root / marker_name
            marker_path.write_text(
                json.dumps(
                    {
                        "archive": str(archive_path.resolve()),
                        "sha256": fingerprint,
                        "file_count": info.file_count,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            if remove_empty_destination:
                destination.rmdir()
            os.replace(temp_root, destination)

    return destination
