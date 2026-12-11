"""Unpaired day/night datasets and CycleGAN directory preparation helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

from src.data.preprocessor import ImagePreprocessor
from src.data.image_metadata import sha256_file

logger = logging.getLogger(__name__)
FOLDER_MAP = {
    ("train", "day"): "trainA",
    ("train", "night"): "trainB",
    ("validation", "day"): "valA",
    ("validation", "night"): "valB",
    ("test", "day"): "testA",
    ("test", "night"): "testB",
}


def _domain(value: Any) -> str:
    value = str(value or "").strip().lower()
    if value in {"day", "daytime", "diurnal"}:
        return "day"
    if value in {"night", "nighttime", "nocturnal"}:
        return "night"
    return "unknown"


def _split(value: Any) -> str | None:
    value = str(value or "").strip().lower()
    return {
        "train": "train",
        "training": "train",
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test",
    }.get(value)


def _safe_processed_path(processed_root: Path, relative: str) -> Path:
    source = (processed_root / relative).resolve()
    try:
        source.relative_to(processed_root.resolve())
    except ValueError as error:
        raise ValueError(f"Processed image path escapes its root: {relative}") from error
    if not source.is_file():
        raise FileNotFoundError(f"Processed image does not exist: {source}")
    return source


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if source.stat().st_size == destination.stat().st_size:
            if sha256_file(source) == sha256_file(destination):
                return
        raise FileExistsError(f"Refusing to overwrite existing image: {destination}")
    try:
        os.link(source, destination)
    except FileExistsError:
        if (
            source.stat().st_size == destination.stat().st_size
            and sha256_file(source) == sha256_file(destination)
        ):
            return
        raise FileExistsError(f"Refusing to overwrite existing image: {destination}")
    except OSError as error:
        if destination.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing image: {destination}"
            ) from error
        logger.info("Hard link unavailable for %s; copying processed output: %s", source, error)
        shutil.copy2(source, destination)


def prepare_cyclegan_dataset(
    records: list[dict[str, Any]],
    processed_root: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Create trainA/B, valA/B, and testA/B from split, preprocessed images.

    The species manifest is independent of the image folders. Hard links are
    preferred so the preprocessed raster is not duplicated on the same volume.
    """
    processed_base = Path(processed_root).resolve()
    cycle_root = Path(output_dir).resolve()
    directories = ("trainA", "trainB", "valA", "valB", "testA", "testB")
    for name in directories:
        (cycle_root / name).mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    counts = {name: 0 for name in directories}
    for record in sorted(records, key=lambda row: str(row.get("image_path", ""))):
        if record.get("is_synthetic") or record.get("source_image_path"):
            raise ValueError(
                "CycleGAN source domains must contain real source images only."
            )
        output_record = dict(record)
        output_record["cyclegan_image_path"] = None
        split_name = _split(record.get("dataset_split"))
        domain_name = _domain(record.get("domain"))
        folder = FOLDER_MAP.get((split_name, domain_name))
        if (
            folder is None
            or record.get("processing_status") not in {None, "processed"}
            or not record.get("processed_image_path")
        ):
            manifest_rows.append(output_record)
            continue

        source = _safe_processed_path(
            processed_base, str(record["processed_image_path"])
        )
        unique_name = source.name
        destination = cycle_root / folder / unique_name
        _link_or_copy(source, destination)
        output_record["cyclegan_image_path"] = destination.relative_to(
            cycle_root
        ).as_posix()
        counts[folder] += 1
        manifest_rows.append(output_record)

    if not counts["trainA"] or not counts["trainB"]:
        raise ValueError(
            "CycleGAN training requires at least one valid day image in trainA "
            "and one valid night image in trainB. Check domain metadata and split sizes."
        )

    manifest_path = cycle_root / "species_manifest.csv"
    fields = [
        "image_path",
        "processed_image_path",
        "cyclegan_image_path",
        "species",
        "domain",
        "dataset_split",
        "split_group",
        "annotation_path",
        "capture_sequence",
        "location_id",
        "camera_id",
        "checksum",
        "source_image_id",
        "source_dataset_root",
        "source_image_absolute_path",
        "is_synthetic",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in manifest_rows:
            row = {}
            for field in fields:
                value = record.get(field)
                if isinstance(value, (list, tuple, set, dict)):
                    value = json.dumps(value, ensure_ascii=False, sort_keys=True)
                row[field] = "" if value is None else value
            writer.writerow(row)

    return {
        "output_dir": str(cycle_root),
        "counts": counts,
        "species_manifest": str(manifest_path),
        "validation_included": bool(counts["valA"] or counts["valB"]),
    }


class CycleGANUnpairedDataset:
    """Map-style unpaired dataset returning normalized NumPy RGB tensors.

    PyTorch's default DataLoader collates the returned arrays into tensors.
    Species labels intentionally remain in the separate species manifest.
    """

    def __init__(
        self,
        records: list[dict[str, Any]],
        processed_root: str | Path,
        *,
        split: str = "train",
        preprocessor: ImagePreprocessor | None = None,
        seed: int = 42,
    ):
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be 'train', 'validation', or 'test'.")
        self.root = Path(processed_root).resolve()
        self.split = split
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.seed = seed
        self.epoch = 0
        self.domain_a = [
            record
            for record in records
            if not record.get("is_synthetic")
            and not record.get("source_image_path")
            and _split(record.get("dataset_split")) == split
            and _domain(record.get("domain")) == "day"
            and record.get("processing_status", "processed") == "processed"
            and record.get("processed_image_path")
        ]
        self.domain_b = [
            record
            for record in records
            if not record.get("is_synthetic")
            and not record.get("source_image_path")
            and _split(record.get("dataset_split")) == split
            and _domain(record.get("domain")) == "night"
            and record.get("processing_status", "processed") == "processed"
            and record.get("processed_image_path")
        ]
        if not self.domain_a or not self.domain_b:
            raise ValueError(
                f"Unpaired {split} dataset needs at least one day and one night image."
            )
        self._b_order: list[int] = []
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        """Set a deterministic independent-domain sampling order for an epoch."""
        import random

        self.epoch = epoch
        self._b_order = list(range(len(self.domain_b)))
        random.Random(self.seed + epoch).shuffle(self._b_order)

    def __len__(self) -> int:
        return max(len(self.domain_a), len(self.domain_b))

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        record_a = self.domain_a[index % len(self.domain_a)]
        record_b = self.domain_b[self._b_order[index % len(self.domain_b)]]
        path_a = _safe_processed_path(
            self.root, str(record_a["processed_image_path"])
        )
        path_b = _safe_processed_path(
            self.root, str(record_b["processed_image_path"])
        )
        return {
            "A": self.preprocessor.process_path(path_a),
            "B": self.preprocessor.process_path(path_b),
            "A_path": record_a["processed_image_path"],
            "B_path": record_b["processed_image_path"],
        }


def create_cyclegan_dataloader(
    dataset: CycleGANUnpairedDataset,
    *,
    batch_size: int,
    workers: int = 0,
    pin_memory: bool = False,
    shuffle: bool = True,
    generator: Any = None,
) -> Any:
    """Create a PyTorch DataLoader lazily so preprocessing works without torch."""
    if batch_size <= 0 or workers < 0:
        raise ValueError("batch_size must be positive and workers non-negative.")
    try:
        from torch.utils.data import DataLoader
    except ImportError as error:
        raise RuntimeError(
            "PyTorch is required to create a CycleGAN DataLoader. "
            "Install the project's training dependencies."
        ) from error
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=pin_memory,
        shuffle=shuffle,
        generator=generator,
    )
