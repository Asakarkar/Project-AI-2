"""Per-image quality review and dataset-level synthetic distribution evaluation."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import random
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from src.data.image_metadata import SUPPORTED_IMAGE_SUFFIXES
from src.data.preprocessor import ImagePreprocessor
from src.evaluation.image_diversity import (
    ImageFeatureExtractor,
    PerceptualDistance,
    calculate_fid,
    calculate_kid,
    extract_image_features,
    find_perceptual_duplicates,
    image_statistics,
    ssim_score,
)
from src.evaluation.species_validation import (
    SpeciesClassifier,
    validate_species_identity,
)
from src.generation.batch_generator import METADATA_FIELDS
from src.generation.image_generator import resolve_inference_device

logger = logging.getLogger(__name__)
QUALITY_LABELS = (
    "Accepted",
    "Manual review required",
    "Rejected",
)
VALIDATION_MANIFEST_FIELDS = (
    *METADATA_FIELDS,
    "quality_classification",
    "quality_reasons",
    "species_validation_status",
    "image_quality",
    "paired_metrics",
)


def _display_text(value: Any) -> str:
    return str(value).encode("ascii", "replace").decode("ascii")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _as_image_tensor(image: Image.Image, *, normalized: bool = False) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return tensor.mul(2.0).sub(1.0) if normalized else tensor


def _read_metadata(metadata_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    if not metadata_dir.is_dir():
        raise FileNotFoundError(f"Generation metadata directory does not exist: {metadata_dir}")
    records: list[tuple[Path, dict[str, Any]]] = []
    for metadata_path in sorted(metadata_dir.glob("*.json")):
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            logger.warning("Skipping invalid generation metadata %s: %s", metadata_path, error)
            continue
        if isinstance(payload, dict) and payload.get("generated_image_id"):
            records.append((metadata_path, payload))
    return records


def _resolve_record_path(root: Path, path_value: Any) -> Path | None:
    if not path_value:
        return None
    path = Path(str(path_value)).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def _source_comparison(
    metadata: dict[str, Any],
    generated_path: Path,
    *,
    device: torch.device,
    lpips_metric: PerceptualDistance | None,
) -> dict[str, Any]:
    source_path = _resolve_record_path(
        Path(metadata.get("source_image_path", "")).parent
        if metadata.get("source_image_path")
        else generated_path.parent,
        metadata.get("source_image_path"),
    )
    result: dict[str, Any] = {
        "ssim": None,
        "lpips": None,
        "source_brightness_mean": None,
        "status": "not_computed",
        "reason": None,
        "source_image_path": str(source_path) if source_path else None,
    }
    if source_path is None or not source_path.is_file():
        result["reason"] = "Source image is unavailable."
        return result
    try:
        generation_settings = metadata.get("generation_settings") or {}
        if generation_settings.get("geometry_mode") == "identity":
            with Image.open(source_path) as opened:
                source_image = ImageOps.exif_transpose(opened).convert("RGB")
        else:
            resolution = int(generation_settings.get("resolution", 0))
            resize_mode = str(generation_settings.get("resize_mode", "letterbox"))
            if resolution <= 0:
                with Image.open(generated_path) as image:
                    resolution = image.width
            preprocessor = ImagePreprocessor(
                resolution=resolution,
                resize_mode=resize_mode,
                normalization="minus_one_one",
            )
            source_pixels = preprocessor.process_path(source_path)
            source_image = Image.fromarray(
                np.clip((source_pixels + 1.0) * 127.5, 0, 255)
                .round()
                .astype(np.uint8)
            )
        with Image.open(generated_path) as opened:
            generated_image = ImageOps.exif_transpose(opened).convert("RGB")
        if source_image.size != generated_image.size:
            raise ValueError(
                "Source and generated image dimensions differ for paired comparison."
            )
        try:
            result["source_brightness_mean"] = image_statistics(
                source_path
            )["brightness_mean"]
        except (
            OSError,
            SyntaxError,
            UnidentifiedImageError,
            ValueError,
            Image.DecompressionBombError,
        ):
            result["source_brightness_mean"] = None
        source_zero_one = _as_image_tensor(source_image)
        generated_zero_one = _as_image_tensor(generated_image)
        result["ssim"] = ssim_score(source_zero_one, generated_zero_one)
        result["status"] = "measured"
        result["comparison_note"] = (
            "Paired source-versus-translation structural similarity; day/night "
            "style changes can lower SSIM and it is not a realism or species metric."
        )
        if lpips_metric is not None:
            source_normalized = source_zero_one.mul(2.0).sub(1.0).to(device)
            generated_normalized = generated_zero_one.mul(2.0).sub(1.0).to(device)
            with torch.inference_mode():
                lpips_result = lpips_metric(source_normalized, generated_normalized)
            if not isinstance(lpips_result, torch.Tensor) or lpips_result.numel() == 0:
                raise ValueError("LPIPS plugin must return a non-empty tensor.")
            if not bool(torch.isfinite(lpips_result).all()):
                raise ValueError("LPIPS plugin returned non-finite values.")
            result["lpips"] = float(lpips_result.detach().float().mean().cpu().item())
    except (
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        FloatingPointError,
        Image.DecompressionBombError,
    ) as error:
        result["status"] = "error"
        result["reason"] = str(error)
    return result


def _validate_record(
    metadata_path: Path,
    metadata: dict[str, Any],
    root: Path,
    *,
    classifier: SpeciesClassifier | None,
    confidence_threshold: float,
    blur_variance_min: float | None,
    device: torch.device,
    lpips_metric: PerceptualDistance | None,
) -> dict[str, Any]:
    generated_path = _resolve_record_path(root, metadata.get("generated_image_path"))
    record: dict[str, Any] = {
        **metadata,
        "metadata_path": str(metadata_path),
        "generated_image_path": str(generated_path) if generated_path else None,
        "image_integrity": "invalid",
        "image_quality": {},
        "species_validation": {
            "status": "manual_review_required",
            "reason": "Generated image is unavailable.",
        },
        "paired_metrics": {
            "ssim": None,
            "lpips": None,
            "status": "not_computed",
            "reason": "Generated image is unavailable.",
        },
        "quality_classification": "Rejected",
        "quality_reasons": [],
    }
    if generated_path is None or not generated_path.is_file():
        record["quality_reasons"].append("Generated image is missing.")
        return record
    try:
        generated_path.relative_to(root)
    except ValueError:
        record["quality_reasons"].append(
            "Generated image path escapes the synthetic output directory."
        )
        return record
    try:
        stats = image_statistics(generated_path)
    except (
        OSError,
        SyntaxError,
        UnidentifiedImageError,
        ValueError,
        Image.DecompressionBombError,
    ) as error:
        record["quality_reasons"].append(f"Generated image is invalid: {error}")
        return record

    record["image_integrity"] = "passed"
    record["image_quality"] = stats
    with Image.open(generated_path) as opened:
        generated_image = ImageOps.exif_transpose(opened).convert("RGB")
        species_result = validate_species_identity(
            generated_image,
            metadata.get("species"),
            classifier,
            confidence_threshold=confidence_threshold,
        )
    record["species_validation"] = species_result
    record["paired_metrics"] = _source_comparison(
        metadata,
        generated_path,
        device=device,
        lpips_metric=lpips_metric,
    )

    excessive_darkness = (
        metadata.get("validation_status") == "manual_review_excessive_darkness"
        or stats["brightness_mean"] < 18.0
    )
    if excessive_darkness:
        record["quality_reasons"].append(
            "Generated image is below the minimum brightness safeguard threshold."
        )
    if blur_variance_min is not None and stats["blur_laplacian_variance"] < blur_variance_min:
        record["quality_reasons"].append(
            "Blur metric is below the configured review threshold."
        )
    if species_result["status"] == "mismatch":
        record["quality_reasons"].append(
            "Independent classifier disagrees with source species."
        )
        record["quality_classification"] = "Rejected"
    elif (
        blur_variance_min is not None
        and stats["blur_laplacian_variance"] < blur_variance_min
    ):
        record["quality_classification"] = "Rejected"
    elif excessive_darkness:
        record["quality_classification"] = "Manual review required"
    elif species_result["status"] == "verified_match":
        record["quality_classification"] = "Accepted"
        record["quality_reasons"].append(
            "Image checks passed and independent classifier matched source species."
        )
    else:
        record["quality_classification"] = "Manual review required"
        record["quality_reasons"].append(
            species_result.get("reason") or "Additional manual review is required."
        )
    return record


def _select_paths(paths: list[Path], maximum: int, seed: int) -> list[Path]:
    if maximum <= 0 or len(paths) <= maximum:
        return paths
    rng = random.Random(seed)
    return sorted(rng.sample(paths, maximum))


def _histogram(
    values: list[float],
    *,
    minimum: float,
    maximum: float,
    bins: int = 16,
) -> dict[str, Any]:
    counts = [0] * bins
    width = (maximum - minimum) / bins
    for value in values:
        index = min(bins - 1, max(0, int((value - minimum) / width)))
        counts[index] += 1
    edges = [minimum + index * width for index in range(bins + 1)]
    return {
        "bin_edges": edges,
        "counts": counts,
        "sample_count": len(values),
    }


def _feature_distribution_metrics(
    generated_paths: list[Path],
    real_night_paths: list[Path] | None,
    extractor: ImageFeatureExtractor | torch.nn.Module | None,
    *,
    device: torch.device,
    batch_size: int,
    max_images: int,
    kid_subsets: int,
    kid_subset_size: int,
    seed: int,
) -> dict[str, Any]:
    empty = {
        "fid": {"status": "not_computed", "value": None},
        "kid": {"status": "not_computed", "value": None},
    }
    if extractor is None:
        reason = "No offline feature extractor was configured."
        empty["fid"]["reason"] = reason
        empty["kid"]["reason"] = reason
        return empty
    if not real_night_paths:
        reason = (
            "FID/KID require a real night-time reference set; source daytime images "
            "are not a valid reference distribution."
        )
        empty["fid"]["reason"] = reason
        empty["kid"]["reason"] = reason
        return empty
    selected_generated = _select_paths(generated_paths, max_images, seed)
    selected_real = _select_paths(real_night_paths, max_images, seed + 1)
    if min(len(selected_generated), len(selected_real)) < 2:
        reason = "At least two valid images per distribution are required."
        empty["fid"]["reason"] = reason
        empty["kid"]["reason"] = reason
        return empty
    try:
        generated_features = extract_image_features(
            selected_generated,
            extractor,
            device=device,
            batch_size=batch_size,
        )
        real_features = extract_image_features(
            selected_real,
            extractor,
            device=device,
            batch_size=batch_size,
        )
        if generated_features.shape[1] != real_features.shape[1]:
            raise ValueError("Feature extractor returned different dimensions.")
        empty["fid"] = {
            "status": "measured",
            "value": calculate_fid(real_features, generated_features),
            "real_sample_count": len(selected_real),
            "generated_sample_count": len(selected_generated),
            "feature_dimension": int(real_features.shape[1]),
            "feature_extractor": getattr(
                extractor, "model_name", extractor.__class__.__name__
            ),
            "reference_domain": "real_night",
            "reference_note": (
                "Distribution-level metric; not a per-image score or proof of "
                "wildlife realism/species consistency."
            ),
        }
        kid_values = calculate_kid(
            real_features,
            generated_features,
            subsets=kid_subsets,
            subset_size=kid_subset_size,
            seed=seed,
        )
        empty["kid"] = {
            "status": "measured",
            **kid_values,
            "real_sample_count": len(selected_real),
            "generated_sample_count": len(selected_generated),
            "feature_extractor": getattr(
                extractor, "model_name", extractor.__class__.__name__
            ),
            "reference_domain": "real_night",
            "reference_note": (
                "Unbiased polynomial-kernel MMD estimate; can be noisy and is not "
                "a per-image quality score."
            ),
        }
    except (OSError, RuntimeError, TypeError, ValueError, FloatingPointError) as error:
        empty["fid"] = {
            "status": "error",
            "value": None,
            "reason": str(error),
        }
        empty["kid"] = {
            "status": "error",
            "value": None,
            "reason": str(error),
        }
    return empty


def _write_quality_visualizations(
    records: list[dict[str, Any]],
    duplicates: list[dict[str, Any]],
    report_dir: Path,
    *,
    preview_limit: int,
) -> dict[str, str]:
    report_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    counts = Counter(record["quality_classification"] for record in records)

    quality_image = Image.new("RGB", (800, 360), "white")
    draw = ImageDraw.Draw(quality_image)
    draw.text((24, 20), "Synthetic image quality classification", fill="black")
    maximum = max((counts[label] for label in QUALITY_LABELS), default=0) or 1
    for index, label in enumerate(QUALITY_LABELS):
        y = 80 + index * 75
        draw.text((24, y + 8), label, fill="black")
        width = int(470 * counts[label] / maximum)
        draw.rectangle((250, y, 250 + width, y + 40), fill=("#3a8f5b", "#d9a441", "#b74747")[index])
        draw.text((260 + width, y + 8), str(counts[label]), fill="black")
    path = report_dir / "synthetic_quality_distribution.png"
    quality_image.save(path)
    outputs[path.name] = str(path)

    species_counts: dict[str, Counter[str]] = {}
    for record in records:
        species = str(record.get("species") or "unknown")
        species_counts.setdefault(species, Counter())[record["quality_classification"]] += 1
    selected_species = sorted(
        species_counts.items(),
        key=lambda item: (-sum(item[1].values()), item[0]),
    )[:20]
    species_height = max(180, 90 + len(selected_species) * 34)
    species_image = Image.new("RGB", (1000, species_height), "white")
    draw = ImageDraw.Draw(species_image)
    draw.text((20, 16), "Quality classification by source species", fill="black")
    colors = {
        "Accepted": "#3a8f5b",
        "Manual review required": "#d9a441",
        "Rejected": "#b74747",
    }
    for index, (species, category_counts) in enumerate(selected_species):
        y = 55 + index * 34
        draw.text((20, y + 7), _display_text(species[:24]), fill="black")
        x = 200
        total = max(1, sum(category_counts.values()))
        for label in QUALITY_LABELS:
            width = round(740 * category_counts[label] / total)
            if width:
                draw.rectangle((x, y, x + width, y + 25), fill=colors[label])
                x += width
    path = report_dir / "species_quality_distribution.png"
    species_image.save(path)
    outputs[path.name] = str(path)

    generated_brightness = [
        record["image_quality"]["brightness_mean"]
        for record in records
        if record.get("image_quality", {}).get("brightness_mean") is not None
    ]
    source_brightness = [
        record["source_brightness_mean"]
        for record in records
        if record.get("source_brightness_mean") is not None
    ]
    histogram = Image.new("RGB", (900, 400), "white")
    draw = ImageDraw.Draw(histogram)
    draw.text((24, 16), "Illumination distribution (grayscale mean, 0-255)", fill="black")
    for values, color, label in (
        (source_brightness, "#4779a8", "Source daytime"),
        (generated_brightness, "#7656a5", "Generated"),
    ):
        counts = _histogram(values, minimum=0, maximum=256)["counts"]
        maximum_bin = max(counts, default=0) or 1
        for index, count in enumerate(counts):
            x0 = 70 + index * 49
            bar_height = int(230 * count / maximum_bin)
            draw.rectangle(
                (x0, 330 - bar_height, x0 + 29, 330),
                fill=color,
            )
        draw.text((70, 350 if label == "Source daytime" else 370), label, fill=color)
    for index in range(17):
        x = 70 + index * 49
        if index % 2 == 0:
            draw.text((x - 3, 334), str(index * 16), fill="black")
    path = report_dir / "illumination_distribution.png"
    histogram.save(path)
    outputs[path.name] = str(path)

    comparison_records = [
        row for row in records
        if row.get("generated_image_path") and row.get("source_image_path")
    ][:preview_limit]
    if comparison_records:
        tile_width, tile_height, label_height = 220, 150, 42
        row_height = tile_height + label_height + 20
        canvas = Image.new(
            "RGB",
            (tile_width * 2 + 20, len(comparison_records) * row_height),
            "white",
        )
        draw = ImageDraw.Draw(canvas)
        for index, record in enumerate(comparison_records):
            y = index * row_height
            for x, key, title in (
                (0, "source_image_path", "Source"),
                (tile_width + 20, "generated_image_path", "Generated"),
            ):
                try:
                    with Image.open(record[key]) as opened:
                        thumb = ImageOps.contain(opened.convert("RGB"), (tile_width, tile_height))
                    canvas.paste(thumb, (x, y + label_height))
                    detail = (
                        f"{title}: {record.get('source_filename', '')}"
                        if title == "Source"
                        else f"{title}: {record['quality_classification']}"
                    )
                    draw.text((x + 2, y + 4), _display_text(detail[:34]), fill="black")
                except (OSError, ValueError, KeyError) as error:
                    draw.text((x + 2, y + 4), f"{title}: unavailable ({error})", fill="red")
            draw.text(
                (2, y + label_height + tile_height + 3),
                _display_text(f"Species: {record.get('species') or 'unknown'}"),
                fill="black",
            )
        path = report_dir / "original_vs_generated.png"
        canvas.save(path)
        outputs[path.name] = str(path)

    duplicate_path = report_dir / "duplicate_detection_report.csv"
    with duplicate_path.open("w", encoding="utf-8", newline="") as file:
        fields = (
            "first_generated_image_id",
            "second_generated_image_id",
            "first_image_path",
            "second_image_path",
            "hamming_distance",
            "status",
        )
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(duplicates)
    outputs[duplicate_path.name] = str(duplicate_path)
    return outputs


def _update_generation_manifest(root: Path, records: list[dict[str, Any]]) -> None:
    manifest_path = root / "generation_manifest.csv"
    rows_by_id = {
        str(record.get("generated_image_id")): record
        for record in records
        if record.get("generated_image_id")
    }
    fields = (*VALIDATION_MANIFEST_FIELDS,)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".generation_manifest.",
        suffix=".tmp",
        dir=root,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for record in sorted(rows_by_id.values(), key=lambda row: row["generated_image_id"]):
                writer.writerow(
                    {
                        **record,
                        "generation_settings": json.dumps(
                            record.get("generation_settings", {}),
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                        "validation_details": json.dumps(
                            record.get("validation_details", {}),
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                        "image_quality": json.dumps(
                            record.get("image_quality", {}),
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                        "paired_metrics": json.dumps(
                            record.get("paired_metrics", {}),
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                        "quality_reasons": json.dumps(
                            record.get("quality_reasons", []),
                            ensure_ascii=False,
                        ),
                        "species_validation_status": record.get(
                            "species_validation", {}
                        ).get("status", "manual_review_required"),
                    }
                )
        os.replace(temporary_name, manifest_path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def evaluate_synthetic_dataset(
    synthetic_dir: str | Path,
    report_dir: str | Path,
    *,
    classifier: SpeciesClassifier | None = None,
    feature_extractor: ImageFeatureExtractor | torch.nn.Module | None = None,
    lpips_metric: PerceptualDistance | torch.nn.Module | None = None,
    real_night_dir: str | Path | None = None,
    device: str | torch.device = "cpu",
    confidence_threshold: float = 0.7,
    blur_variance_min: float | None = None,
    phash_distance: int = 4,
    feature_batch_size: int = 16,
    max_metric_images: int = 5000,
    kid_subsets: int = 10,
    kid_subset_size: int = 1000,
    preview_limit: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate generated outputs, update sidecars, and write an evidence report."""
    root = Path(synthetic_dir).expanduser().resolve()
    report_root = Path(report_dir).expanduser().resolve()
    if (
        not isinstance(confidence_threshold, (int, float))
        or isinstance(confidence_threshold, bool)
        or not math.isfinite(confidence_threshold)
        or confidence_threshold < 0
        or confidence_threshold > 1
    ):
        raise ValueError("confidence_threshold must be in [0, 1].")
    if blur_variance_min is not None and (
        not math.isfinite(blur_variance_min) or blur_variance_min < 0
    ):
        raise ValueError("blur_variance_min must be finite and non-negative.")
    if phash_distance < 0 or feature_batch_size <= 0 or max_metric_images <= 0:
        raise ValueError("Hash distance must be non-negative and metric limits positive.")
    if preview_limit < 0:
        raise ValueError("preview_limit must be non-negative.")
    resolved_device = resolve_inference_device(device)
    if isinstance(classifier, torch.nn.Module):
        classifier = classifier.to(resolved_device).eval()
    if isinstance(lpips_metric, torch.nn.Module):
        lpips_metric = lpips_metric.to(resolved_device).eval()
    night_paths: list[Path] | None = None
    if real_night_dir is not None:
        night_root = Path(real_night_dir).expanduser().resolve()
        if not night_root.is_dir():
            raise FileNotFoundError(f"Real-night reference directory does not exist: {night_root}")
        night_paths = sorted(
            path.resolve()
            for path in night_root.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        )
        night_paths = [path for path in night_paths if _image_decodes(path)]
    sidecars = _read_metadata(root / "metadata")
    if not sidecars:
        raise ValueError(f"No generated-image metadata found under {root / 'metadata'}.")

    records = [
        _validate_record(
            metadata_path,
            metadata,
            root,
            classifier=classifier,
            confidence_threshold=confidence_threshold,
            blur_variance_min=blur_variance_min,
            device=resolved_device,
            lpips_metric=lpips_metric,
        )
        for metadata_path, metadata in sidecars
    ]
    duplicate_records = find_perceptual_duplicates(
        records,
        max_hamming_distance=phash_distance,
    )
    duplicate_ids: set[str] = set()
    for duplicate in duplicate_records:
        duplicate_ids.add(str(duplicate["first_generated_image_id"]))
        duplicate_ids.add(str(duplicate["second_generated_image_id"]))
    for record in records:
        if str(record.get("generated_image_id")) in duplicate_ids:
            record["quality_reasons"].append(
                "Perceptual-hash duplicate candidate requires manual review."
            )
            if record["quality_classification"] == "Accepted":
                record["quality_classification"] = "Manual review required"

    for (metadata_path, _), record in zip(sidecars, records):
        sidecar_payload = {
            key: value
            for key, value in record.items()
            if key not in {"metadata_path"}
        }
        sidecar_payload["quality_classification"] = record["quality_classification"]
        sidecar_payload["quality_reasons"] = record["quality_reasons"]
        sidecar_payload["species_validation"] = record["species_validation"]
        sidecar_payload["image_quality"] = record["image_quality"]
        sidecar_payload["paired_metrics"] = record["paired_metrics"]
        _atomic_json(metadata_path, sidecar_payload)

    valid_generated_paths = [
        Path(record["generated_image_path"])
        for record in records
        if record.get("image_integrity") == "passed"
        and record.get("generated_image_path")
    ]
    distribution_metrics = _feature_distribution_metrics(
        valid_generated_paths,
        night_paths,
        feature_extractor,
        device=resolved_device,
        batch_size=feature_batch_size,
        max_images=max_metric_images,
        kid_subsets=kid_subsets,
        kid_subset_size=kid_subset_size,
        seed=seed,
    )

    valid_ssim = [
        record["paired_metrics"]["ssim"]
        for record in records
        if record.get("paired_metrics", {}).get("ssim") is not None
    ]
    valid_lpips = [
        record["paired_metrics"]["lpips"]
        for record in records
        if record.get("paired_metrics", {}).get("lpips") is not None
    ]
    metrics: dict[str, Any] = {
        **distribution_metrics,
        "ssim": {
            "status": "measured" if valid_ssim else "not_computed",
            "mean": float(np.mean(valid_ssim)) if valid_ssim else None,
            "sample_count": len(valid_ssim),
            "comparison": "paired_source_vs_generated",
            "limitation": (
                "Day/night style changes can reduce SSIM; it is not a realism "
                "or species-preservation score."
            ),
        },
        "lpips": {
            "status": "measured" if valid_lpips else (
                "not_configured" if lpips_metric is None else "not_computed"
            ),
            "mean": float(np.mean(valid_lpips)) if valid_lpips else None,
            "sample_count": len(valid_lpips),
            "comparison": "paired_source_vs_generated",
            "limitation": (
                "LPIPS measures perceptual distance, not target-domain realism or "
                "species identity; use an independently validated feature model."
            ),
        },
    }

    quality_counts = Counter(record["quality_classification"] for record in records)
    species_counts: dict[str, Counter[str]] = {}
    for record in records:
        label = str(record.get("species") or "unknown")
        species_counts.setdefault(label, Counter())[record["quality_classification"]] += 1
    brightness = [
        record["image_quality"]["brightness_mean"]
        for record in records
        if record.get("image_quality", {}).get("brightness_mean") is not None
    ]
    contrast = [
        record["image_quality"]["contrast_stddev"]
        for record in records
        if record.get("image_quality", {}).get("contrast_stddev") is not None
    ]
    blur = [
        record["image_quality"]["blur_laplacian_variance"]
        for record in records
        if record.get("image_quality", {}).get("blur_laplacian_variance") is not None
    ]
    for record in records:
        record["source_brightness_mean"] = record.get(
            "paired_metrics", {}
        ).get("source_brightness_mean")
    source_brightness = [
        record["source_brightness_mean"]
        for record in records
        if record.get("source_brightness_mean") is not None
    ]

    report_root.mkdir(parents=True, exist_ok=True)
    visualizations = _write_quality_visualizations(
        records,
        duplicate_records,
        report_root,
        preview_limit=preview_limit,
    )
    report = {
        "synthetic_directory": str(root),
        "reference_real_night_directory": (
            str(Path(real_night_dir).expanduser().resolve())
            if real_night_dir is not None
            else None
        ),
        "total_images": len(records),
        "quality_distribution": {
            label: quality_counts.get(label, 0) for label in QUALITY_LABELS
        },
        "species_quality_distribution": {
            species: {label: counts.get(label, 0) for label in QUALITY_LABELS}
            for species, counts in sorted(species_counts.items())
        },
        "image_quality_summary": {
            "brightness_mean": float(np.mean(brightness)) if brightness else None,
            "brightness_stddev": float(np.std(brightness)) if brightness else None,
            "contrast_mean": float(np.mean(contrast)) if contrast else None,
            "contrast_stddev": float(np.std(contrast)) if contrast else None,
            "blur_laplacian_variance_mean": float(np.mean(blur)) if blur else None,
            "blur_threshold": blur_variance_min,
            "brightness_sample_count": len(brightness),
            "brightness_distribution": _histogram(
                brightness, minimum=0, maximum=256
            ),
            "contrast_distribution": _histogram(
                contrast, minimum=0, maximum=128
            ),
            "illumination_distribution": {
                "source_day": _histogram(
                    source_brightness, minimum=0, maximum=256
                ),
                "generated": _histogram(brightness, minimum=0, maximum=256),
            },
        },
        "species_validation_summary": {
            "classifier": (
                getattr(classifier, "model_name", classifier.__class__.__name__)
                if classifier is not None
                else None
            ),
            "status_counts": dict(
                Counter(record["species_validation"]["status"] for record in records)
            ),
            "manual_validation_required_count": sum(
                record["species_validation"]["status"] != "verified_match"
                for record in records
            ),
        },
        "metrics": metrics,
        "duplicate_candidate_count": len(duplicate_records),
        "duplicate_detection": duplicate_records,
        "metric_guidance": {
            "fid": (
                "Use generated night images against a representative held-out real "
                "night distribution with the same fixed, offline feature extractor. "
                "FID is distribution-level, sample-size-sensitive, and can miss "
                "species/geometry errors."
            ),
            "kid": (
                "Use the same real-night reference and fixed feature extractor as "
                "FID. KID is an unbiased polynomial-kernel MMD estimate but may be "
                "noisy, especially for small sample sets."
            ),
            "lpips": (
                "Use only with an explicitly supplied, validated LPIPS model. The "
                "source/generated pair is not a ground-truth night image; style "
                "translation intentionally changes appearance."
            ),
            "ssim": (
                "Paired source/generated SSIM is a limited structure signal. It is "
                "not a realism metric and day/night illumination can alter it."
            ),
            "brightness_contrast_blur": (
                "Descriptive per-image diagnostics; thresholds are scene/device "
                "dependent and should not be treated as universal quality truth."
            ),
            "perceptual_duplicates": (
                "pHash pairs are candidate duplicates that require review, not proof "
                "of identical content."
            ),
        },
        "images": records,
        "visualizations": visualizations,
        "report_path": str(report_root / "synthetic_quality_report.json"),
    }
    report_path = report_root / "synthetic_quality_report.json"
    _atomic_json(report_path, report)
    _update_generation_manifest(root, records)
    return report


def _image_decodes(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, SyntaxError, UnidentifiedImageError, Image.DecompressionBombError):
        return False
