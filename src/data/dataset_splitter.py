"""Reproducible group-aware splits with synthetic-data leakage safeguards."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_SPLIT_FRACTIONS = {
    "train": 0.8,
    "validation": 0.1,
    "test": 0.1,
}
DEFAULT_GROUP_FIELDS = (
    "capture_sequence",
    "group_id",
    "location_id",
    "camera_id",
    "checksum",
)
FIELD_ALIASES = {
    "capture_sequence": ("capture_sequence", "sequence_id", "seq_id", "event_id"),
    "group_id": ("group_id", "capture_group"),
    "location_id": ("location_id", "location", "site_id"),
    "camera_id": ("camera_id", "camera", "station_id", "trap_id"),
    "checksum": ("checksum", "sha256"),
}
SPLIT_ORDER = ("train", "validation", "test")


class DatasetSplitError(ValueError):
    """Raised when a safe, reproducible partition cannot be constructed."""


def _is_synthetic(record: dict[str, Any]) -> bool:
    value = record.get("is_synthetic")
    marked = value is True or str(value).strip().lower() in {"1", "true", "yes"}
    return marked or bool(record.get("source_image_path"))


def _field_value(record: dict[str, Any], field: str) -> str | None:
    for alias in FIELD_ALIASES.get(field, (field,)):
        value = record.get(alias)
        if value not in (None, ""):
            if isinstance(value, (list, tuple, set)):
                value = json.dumps(sorted(str(item) for item in value))
            return str(value).strip()
    return None


def _normalize_path(value: Any) -> str:
    return Path(str(value).replace("\\", "/")).as_posix().casefold()


def _selected_group_token(
    record: dict[str, Any],
    group_fields: tuple[str, ...],
    fallback_index: int,
) -> tuple[str, ...]:
    for field in group_fields:
        value = _field_value(record, field)
        if value is None:
            continue
        if field == "capture_sequence":
            return ("capture_sequence", value)
        return (field, value)
    if _field_value(record, "checksum"):
        return ("checksum", _field_value(record, "checksum") or "")
    path = record.get("image_path")
    return ("image_path", _normalize_path(path) if path else str(fallback_index))


def _domain(record: dict[str, Any]) -> str:
    value = str(record.get("domain") or "unknown").strip().lower()
    if value in {"day", "daytime", "diurnal"}:
        return "day"
    if value in {"night", "nighttime", "nocturnal"}:
        return "night"
    return "unknown"


def _normalize_fractions(
    fractions: dict[str, float] | None,
) -> dict[str, float]:
    if fractions is None:
        normalized = dict(DEFAULT_SPLIT_FRACTIONS)
    else:
        unknown = set(fractions) - set(SPLIT_ORDER)
        if unknown:
            raise DatasetSplitError(f"Unknown split names: {sorted(unknown)}")
        normalized = {name: float(fractions.get(name, 0.0)) for name in SPLIT_ORDER}
    if any(not math.isfinite(value) or value < 0 for value in normalized.values()):
        raise DatasetSplitError("Split fractions must be finite and non-negative.")
    if not math.isclose(sum(normalized.values()), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise DatasetSplitError("Train, validation, and test fractions must sum to 1.")
    if normalized["train"] <= 0:
        raise DatasetSplitError("The training split must have a positive fraction.")
    return normalized


class _UnionFind:
    def __init__(self, size: int):
        self.parents = list(range(size))
        self.ranks = [0] * size

    def find(self, value: int) -> int:
        while self.parents[value] != value:
            self.parents[value] = self.parents[self.parents[value]]
            value = self.parents[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if self.ranks[left_root] < self.ranks[right_root]:
            left_root, right_root = right_root, left_root
        self.parents[right_root] = left_root
        if self.ranks[left_root] == self.ranks[right_root]:
            self.ranks[left_root] += 1


def _make_groups(
    records: list[dict[str, Any]],
    group_fields: tuple[str, ...],
) -> tuple[list[tuple[str, list[int]]], set[str]]:
    union_find = _UnionFind(len(records))
    first_by_token: dict[tuple[str, ...], int] = {}
    selected_fields: set[str] = set()
    for index, record in enumerate(records):
        token = _selected_group_token(record, group_fields, index)
        selected_fields.add(token[0])
        previous = first_by_token.setdefault(token, index)
        union_find.union(index, previous)

        checksum = _field_value(record, "checksum")
        if checksum:
            checksum_token = ("checksum", checksum)
            selected_fields.add("checksum")
            previous_checksum = first_by_token.setdefault(checksum_token, index)
            union_find.union(index, previous_checksum)

    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        components[union_find.find(index)].append(index)

    groups: list[tuple[str, list[int]]] = []
    for indices in components.values():
        member_paths = sorted(
            str(records[index].get("image_path") or index) for index in indices
        )
        key = hashlib.sha256(
            json.dumps(member_paths, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
        groups.append((key, indices))
    return groups, selected_fields


def _assign_groups(
    groups: list[tuple[str, list[int]]],
    records: list[dict[str, Any]],
    fractions: dict[str, float],
    seed: int,
) -> dict[str, str]:
    required = [name for name in SPLIT_ORDER if fractions[name] > 0]
    if len(groups) < len(required):
        raise DatasetSplitError(
            f"Cannot populate {len(required)} requested splits from only "
            f"{len(groups)} independent groups. Reduce split count or provide more groups."
        )

    rng = random.Random(seed)
    shuffled_groups = list(groups)
    rng.shuffle(shuffled_groups)
    shuffled_groups.sort(key=lambda item: -len(item[1]))

    total_images = len(records)
    domain_totals = Counter(_domain(record) for record in records)
    target_total = {name: total_images * fractions[name] for name in SPLIT_ORDER}
    target_domain = {
        name: {
            domain: count * fractions[name]
            for domain, count in domain_totals.items()
        }
        for name in SPLIT_ORDER
    }
    counts = Counter({name: 0 for name in SPLIT_ORDER})
    domain_counts: dict[str, Counter[str]] = {
        name: Counter() for name in SPLIT_ORDER
    }
    group_counts = Counter({name: 0 for name in SPLIT_ORDER})
    assignments: dict[str, str] = {}
    tie_break = list(SPLIT_ORDER)
    rng.shuffle(tie_break)

    for position, (group_key, indices) in enumerate(shuffled_groups):
        group_domains = Counter(_domain(records[index]) for index in indices)
        remaining_groups = len(shuffled_groups) - position
        empty_splits = [
            name for name in required if group_counts[name] == 0
        ]
        candidates = (
            empty_splits
            if empty_splits and len(empty_splits) == remaining_groups
            else required
        )

        def score(candidate: str) -> float:
            total_score = 0.0
            for split in SPLIT_ORDER:
                updated = counts[split] + (len(indices) if split == candidate else 0)
                total_score += (
                    (updated - target_total[split]) / max(total_images, 1)
                ) ** 2
                for domain, total in domain_totals.items():
                    domain_updated = domain_counts[split][domain]
                    if split == candidate:
                        domain_updated += group_domains[domain]
                    total_score += (
                        (domain_updated - target_domain[split][domain])
                        / max(total, 1)
                    ) ** 2
            return total_score

        chosen = min(candidates, key=lambda split: (score(split), tie_break.index(split)))
        counts[chosen] += len(indices)
        domain_counts[chosen].update(group_domains)
        group_counts[chosen] += 1
        assignments[group_key] = chosen
    return assignments


def split_dataset(
    records: list[dict[str, Any]],
    *,
    fractions: dict[str, float] | None = None,
    seed: int = 42,
    group_fields: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Assign grouped source images reproducibly and keep synthetic data train-only.

    Capture sequences are preferred over camera/location IDs. Identical
    checksums are always joined into the same group, even when another grouping
    field was selected.
    """
    ratios = _normalize_fractions(fractions)
    fields = tuple(group_fields or DEFAULT_GROUP_FIELDS)
    if any(not isinstance(field, str) or not field.strip() for field in fields):
        raise DatasetSplitError("group_fields must contain non-empty field names.")

    source_records: list[dict[str, Any]] = []
    synthetic_records: list[dict[str, Any]] = []
    for record in records:
        if _is_synthetic(record):
            synthetic_records.append(record)
            continue
        if record.get("is_valid") is False:
            raise DatasetSplitError(
                f"Invalid image must be filtered before splitting: {record.get('image_path')}"
            )
        source_records.append(dict(record))

    source_records.sort(key=lambda row: str(row.get("image_path", "")))
    paths = [str(row.get("image_path", "")) for row in source_records]
    if len(paths) != len(set(paths)):
        raise DatasetSplitError("Source image_path values must be unique.")

    groups, used_fields = _make_groups(source_records, fields)
    group_assignments = _assign_groups(groups, source_records, ratios, seed) if groups else {}
    group_for_index: dict[int, str] = {}
    for key, indices in groups:
        for index in indices:
            group_for_index[index] = key

    assigned: list[dict[str, Any]] = []
    source_split_by_path: dict[str, str] = {}
    source_split_by_id: dict[str, list[str]] = defaultdict(list)
    source_group_by_path: dict[str, str] = {}
    for index, record in enumerate(source_records):
        group_key = group_for_index[index]
        split_name = group_assignments[group_key]
        record["dataset_split"] = split_name
        record["split_group"] = group_key
        assigned.append(record)
        image_path = record.get("image_path")
        if image_path:
            normalized_path = _normalize_path(image_path)
            source_split_by_path[normalized_path] = split_name
            source_group_by_path[normalized_path] = group_key
            if Path(str(image_path)).name:
                source_split_by_id[Path(str(image_path)).name.casefold()].append(
                    split_name
                )
        for identifier in ("image_id", "id"):
            if record.get(identifier) not in (None, ""):
                source_split_by_id[str(record[identifier]).casefold()].append(
                    split_name
                )

    for record in synthetic_records:
        source_reference = record.get("source_image_path")
        source_split = None
        if source_reference:
            source_split = source_split_by_path.get(_normalize_path(source_reference))
            if source_split is None:
                basename = Path(str(source_reference)).name.casefold()
                possible_splits = set(source_split_by_id.get(basename, []))
                source_split = next(iter(possible_splits)) if len(possible_splits) == 1 else None
        if source_split is None:
            source_id = record.get("source_image_id")
            if source_id not in (None, ""):
                possible_splits = set(
                    source_split_by_id.get(str(source_id).casefold(), [])
                )
                source_split = (
                    next(iter(possible_splits)) if len(possible_splits) == 1 else None
                )
        if source_split is None:
            raise DatasetSplitError(
                "Synthetic records require a resolvable source_image_path or source_image_id."
            )
        if source_split != "train":
            raise DatasetSplitError(
                "Synthetic data derived from validation/test sources is rejected to "
                "prevent leakage; generate training synthetic data from train sources only."
            )
        synthetic = dict(record)
        synthetic["dataset_split"] = "train"
        group_key = (
            source_group_by_path.get(_normalize_path(source_reference))
            if source_reference
            else None
        )
        synthetic["split_group"] = group_key or "synthetic-train"
        assigned.append(synthetic)

    assigned.sort(
        key=lambda row: (
            SPLIT_ORDER.index(row["dataset_split"])
            if row.get("dataset_split") in SPLIT_ORDER
            else len(SPLIT_ORDER),
            str(row.get("image_path", "")),
        )
    )
    split_counts = Counter(row["dataset_split"] for row in assigned)
    return {
        "records": assigned,
        "fractions": ratios,
        "seed": seed,
        "group_fields": sorted(used_fields),
        "group_count": len(groups),
        "groups_by_split": {
            name: len(
                {
                    row["split_group"]
                    for row in assigned
                    if row["dataset_split"] == name and not _is_synthetic(row)
                }
            )
            for name in SPLIT_ORDER
        },
        "images_by_split": {name: split_counts.get(name, 0) for name in SPLIT_ORDER},
    }


def write_split_manifest(records: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Write all canonical fields plus split-group and synthetic provenance."""
    import csv

    from src.data.metadata_parser import CANONICAL_FIELDS

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        *CANONICAL_FIELDS,
        "split_group",
        "is_synthetic",
        "source_image_path",
        "source_image_id",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in sorted(records, key=lambda row: str(row.get("image_path", ""))):
            writer.writerow(
                {
                    field: (
                        json.dumps(record[field], ensure_ascii=False, sort_keys=True)
                        if isinstance(record.get(field), (list, dict, tuple, set))
                        else record.get(field) if record.get(field) is not None else ""
                    )
                    for field in fields
                }
            )
    return path
