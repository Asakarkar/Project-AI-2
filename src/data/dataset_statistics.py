"""Reproducible dataset summaries, CSV reports, and visual previews."""

from __future__ import annotations

import csv
import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from src.data.manifest_generator import write_manifest

logger = logging.getLogger(__name__)


def _display_text(value: Any) -> str:
    return str(value).encode("ascii", "replace").decode("ascii")


def _count_values(records: list[dict[str, Any]], field: str, unknown: str) -> Counter[str]:
    result: Counter[str] = Counter()
    for record in records:
        value = record.get(field)
        if isinstance(value, list):
            for item in value:
                result[str(item)] += 1
        elif value not in (None, ""):
            result[str(value)] += 1
        else:
            result[unknown] += 1
    return result


def _resolution_distribution(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for record in records:
        width, height = record.get("image_width"), record.get("image_height")
        key = f"{width}x{height}" if width is not None and height is not None else "unknown"
        counts[key] += 1
    return dict(sorted(counts.items()))


def _size_distribution(records: list[dict[str, Any]]) -> dict[str, int]:
    buckets = {
        "<100 KB": 0,
        "100 KB-1 MB": 0,
        "1-5 MB": 0,
        ">=5 MB": 0,
        "unknown": 0,
    }
    for record in records:
        size = record.get("file_size")
        if not isinstance(size, (int, float)):
            buckets["unknown"] += 1
        elif size < 100 * 1024:
            buckets["<100 KB"] += 1
        elif size < 1024 * 1024:
            buckets["100 KB-1 MB"] += 1
        elif size < 5 * 1024 * 1024:
            buckets["1-5 MB"] += 1
        else:
            buckets[">=5 MB"] += 1
    return buckets


def _write_count_csv(path: Path, column_name: str, counts: Counter[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([column_name, "image_count"])
        for label, count in sorted(counts.items()):
            writer.writerow([label, count])


def create_sample_grid(
    inspection: dict[str, Any],
    output_path: str | Path,
    *,
    limit: int = 16,
    tile_size: tuple[int, int] = (192, 160),
) -> Path | None:
    """Write a clearly labelled preview grid; source images are never modified."""
    root = Path(inspection["root"])
    records = [record for record in inspection["records"] if record["is_valid"]][:limit]
    if not records:
        return None

    columns = min(4, len(records))
    rows = math.ceil(len(records) / columns)
    padding, header = 10, 34
    width = columns * tile_size[0] + (columns + 1) * padding
    height = rows * (tile_size[1] + header) + (rows + 1) * padding + 34
    grid = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(grid)
    draw.text((padding, 8), "PREVIEW ONLY - NOT SCIENTIFIC EVIDENCE", fill="darkred")

    for index, record in enumerate(records):
        x = padding + (index % columns) * (tile_size[0] + padding)
        y = 38 + padding + (index // columns) * (tile_size[1] + header)
        try:
            with Image.open(root / record["image_path"]) as image:
                thumbnail = ImageOps.contain(image.convert("RGB"), tile_size)
            tile = Image.new("RGB", tile_size, "#e8e8e8")
            tile.paste(
                thumbnail,
                ((tile_size[0] - thumbnail.width) // 2, (tile_size[1] - thumbnail.height) // 2),
            )
            grid.paste(tile, (x, y))
            label = _display_text(
                f"{record.get('species') or 'unknown'} | {record['image_filename']}"
            )
            draw.text((x, y + tile_size[1] + 3), label[:48], fill="black")
        except (OSError, ValueError) as error:
            logger.warning("Cannot include preview for %s: %s", record["image_path"], error)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(path)
    return path


def _create_distribution_chart(
    species: Counter[str], domains: Counter[str], output_path: Path
) -> Path:
    width, height = 960, 540
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 16), "Dataset distribution overview", fill="black")
    sections = [
        ("Images by species (top 10)", species.most_common(10), 44),
        ("Images by domain", domains.most_common(), 292),
    ]
    for title, entries, top in sections:
        draw.text((24, top), title, fill="black")
        if not entries:
            draw.text((32, top + 28), "No values available", fill="gray")
            continue
        max_count = max(count for _, count in entries) or 1
        bar_top = top + 24
        bar_height = min(24, 180 // len(entries)) if len(entries) > 1 else 28
        for index, (label, count) in enumerate(entries):
            y = bar_top + index * (bar_height + 5)
            label_text = _display_text(label)[:20]
            draw.text((32, y + 3), label_text, fill="black")
            x0, x1 = 210, 210 + int(560 * count / max_count)
            draw.rectangle((x0, y, x1, y + bar_height), fill="#4678a8")
            draw.text((x1 + 8, y + 3), str(count), fill="black")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path


def generate_statistics(
    inspection: dict[str, Any],
    validation: dict[str, Any],
    report_dir: str | Path,
    manifest_path: str | Path,
) -> dict[str, Any]:
    report_root = Path(report_dir)
    report_root.mkdir(parents=True, exist_ok=True)
    records = inspection["records"]
    structure = inspection["structure"]
    species = _count_values(records, "species", "unknown")
    domains = _count_values(records, "domain", "unknown")
    splits = _count_values(records, "dataset_split", "unknown")
    missing_metadata = {
        field: sum(record.get(field) in (None, "") for record in records)
        for field in (
            "species",
            "domain",
            "image_width",
            "image_height",
            "annotation_path",
            "dataset_split",
            "capture_timestamp",
            "camera_id",
            "capture_sequence",
            "location_id",
            "group_id",
        )
    }
    detection_format = structure.dataset_format in {"coco_detection", "yolo_detection"}
    annotation_availability = dict(
        sorted(
            Counter(
                "available"
                if record.get("annotation_path")
                else "missing"
                if detection_format
                else "not_applicable"
                for record in records
            ).items()
        )
    )
    summary = {
        "source": inspection["root"],
        "dataset_format": structure.dataset_format,
        "confidence": structure.confidence,
        "total_image_count": len(records),
        "images_by_species": dict(sorted(species.items())),
        "images_by_domain": dict(sorted(domains.items())),
        "images_by_split": dict(sorted(splits.items())),
        "image_resolution_distribution": _resolution_distribution(records),
        "file_size_distribution": _size_distribution(records),
        "corrupted_image_count": validation["corrupted_image_count"],
        "duplicate_image_count": validation["duplicate_image_count"],
        "annotation_availability": annotation_availability,
        "missing_metadata_count_by_field": missing_metadata,
        "validation_valid": validation["valid"],
    }

    (report_root / "dataset_structure.json").write_text(
        json.dumps(structure.to_dict(), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (report_root / "dataset_validation.json").write_text(
        json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_count_csv(report_root / "species_distribution.csv", "species", species)
    _write_count_csv(report_root / "domain_distribution.csv", "domain", domains)
    _create_distribution_chart(
        species, domains, report_root / "dataset_distribution_chart.png"
    )
    with (report_root / "image_quality_report.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        fields = ["image_path", "status", "error", "file_size", "image_width", "image_height"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(inspection["quality"])

    manifest = Path(manifest_path)
    write_manifest(records, manifest)
    preview_path = create_sample_grid(inspection, report_root / "image_preview_grid.png")
    summary["report_files"] = [
        "dataset_summary.json",
        "dataset_validation.json",
        "dataset_structure.json",
        "species_distribution.csv",
        "domain_distribution.csv",
        "dataset_distribution_chart.png",
        "image_quality_report.csv",
    ]
    if preview_path is not None:
        summary["report_files"].append("image_preview_grid.png")
    summary["manifest_path"] = str(manifest)
    (report_root / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary
