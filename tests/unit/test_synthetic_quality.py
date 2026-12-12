import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from scripts.validate_synthetic import main as validate_synthetic_main
from src.evaluation.image_diversity import (
    calculate_fid,
    calculate_kid,
    find_perceptual_duplicates,
    image_statistics,
    perceptual_hash,
    ssim_score,
)
from src.evaluation.species_validation import (
    SpeciesPrediction,
    validate_species_identity,
)
from src.evaluation.synthetic_quality import (
    _source_comparison,
    evaluate_synthetic_dataset,
)
from src.generation.condition_manager import ConditionManager


class MockSpeciesClassifier:
    model_name = "mock-species-checker"

    def __init__(self, species="zebra", confidence=0.99):
        self.species = species
        self.confidence = confidence

    def predict(self, image):
        return SpeciesPrediction(self.species, self.confidence)


class MockFeatureExtractor(torch.nn.Module):
    model_name = "mock-feature-extractor-for-tests"

    def forward(self, images):
        return images.mean(dim=(2, 3))


class MockLPIPS(torch.nn.Module):
    def forward(self, first, second):
        return (first - second).abs().mean(dim=(1, 2, 3), keepdim=True)


def test_paired_quality_comparison_supports_identity_geometry_simulation(tmp_path):
    source_path = tmp_path / "source.png"
    generated_path = tmp_path / "generated.png"
    _pattern(source_path, 3, (150, 130, 110))
    with Image.open(source_path) as source:
        generated, _ = ConditionManager().apply(
            source,
            ["low_illumination"],
            settings={"low_illumination": 0.35},
            seed=42,
        )
    generated.save(generated_path)

    comparison = _source_comparison(
        {
            "source_image_path": str(source_path),
            "generation_settings": {"geometry_mode": "identity"},
        },
        generated_path,
        device=torch.device("cpu"),
        lpips_metric=None,
    )

    assert comparison["status"] == "measured"
    assert comparison["ssim"] is not None
    assert comparison["source_brightness_mean"] is not None


def _pattern(path: Path, seed: int, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (48, 48), color)
    draw = ImageDraw.Draw(image)
    for index in range(5):
        x = (seed * 7 + index * 9) % 42
        y = (seed * 3 + index * 7) % 34
        draw.rectangle((x, y, x + 5, y + 4), fill=(240 - index * 20, 220, 40 + seed))
    image.save(path)


def _make_synthetic_root(tmp_path, count=3):
    root = tmp_path / "synthetic"
    metadata_dir = root / "metadata"
    images_dir = root / "images"
    metadata_dir.mkdir(parents=True)
    images_dir.mkdir()
    for index in range(count):
        source = tmp_path / "sources" / f"day-{index}.png"
        generated = images_dir / f"generated-{index}.png"
        _pattern(source, index + 1, (160, 140, 120))
        _pattern(generated, index + 10, (20 + index * 15, 30, 45))
        generated_id = f"generated-{index}"
        record = {
            "source_image_id": f"source-{index}",
            "generated_image_id": generated_id,
            "source_image_path": str(source),
            "source_relative_path": source.name,
            "source_filename": source.name,
            "generated_image_path": str(generated),
            "species": "zebra",
            "model_checkpoint": "mock.pt",
            "model_checkpoint_sha256": "test-checksum",
            "generation_timestamp": "2026-01-01T00:00:00+00:00",
            "generation_settings": {
                "resolution": 48,
                "resize_mode": "letterbox",
                "conditions": [],
            },
            "validation_status": "image_integrity_passed_species_unverified",
            "validation_details": {"species_consistency": "not_evaluated"},
        }
        (metadata_dir / f"{generated_id}.json").write_text(
            json.dumps(record), encoding="utf-8"
        )
    return root


def test_image_statistics_phash_and_duplicate_candidates(tmp_path):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    _pattern(first, 4, (60, 90, 120))
    first_image = Image.open(first)
    first_image.save(second)

    stats = image_statistics(first)
    records = [
        {
            "generated_image_id": "one",
            "generated_image_path": str(first),
            "perceptual_hash": perceptual_hash(Image.open(first)),
        },
        {
            "generated_image_id": "two",
            "generated_image_path": str(second),
            "perceptual_hash": perceptual_hash(Image.open(second)),
        },
    ]

    duplicates = find_perceptual_duplicates(records, max_hamming_distance=0)

    assert stats["width"] == 48
    assert stats["color_mode"] == "RGB"
    assert stats["brightness_mean"] > 0
    assert stats["contrast_stddev"] > 0
    assert stats["blur_laplacian_variance"] >= 0
    assert len(duplicates) == 1
    assert duplicates[0]["status"] == "candidate_requires_review"


def test_fid_kid_and_ssim_are_computed_from_supplied_features():
    features = torch.tensor([[0.0, 0.5], [1.0, 0.5], [0.2, 0.8]])

    assert calculate_fid(features, features) == pytest.approx(0.0, abs=1e-8)
    kid = calculate_kid(
        features,
        features,
        subsets=3,
        subset_size=2,
        seed=7,
    )
    assert kid["subsets"] == 3
    assert kid["subset_size"] == 2
    assert np.isfinite(kid["mean"])
    identical = torch.rand(1, 3, 32, 32)
    assert ssim_score(identical, identical) == pytest.approx(1.0, abs=1e-6)


def test_species_validation_never_accepts_without_independent_classifier():
    image = Image.new("RGB", (12, 12), "gray")

    unavailable = validate_species_identity(image, "zebra", None)
    mismatch = validate_species_identity(
        image,
        "zebra",
        MockSpeciesClassifier(species="lion"),
    )
    uncertain = validate_species_identity(
        image,
        "zebra",
        MockSpeciesClassifier(confidence=0.2),
    )

    assert unavailable["status"] == "manual_review_required"
    assert unavailable["verified_match"] is False
    assert mismatch["status"] == "mismatch"
    assert mismatch["verified_match"] is False
    assert uncertain["status"] == "manual_review_required"


def test_quality_report_marks_unverified_species_for_manual_review(tmp_path):
    synthetic_root = _make_synthetic_root(tmp_path, count=2)

    report = evaluate_synthetic_dataset(
        synthetic_root,
        tmp_path / "reports",
        device="cpu",
        phash_distance=0,
    )

    assert report["total_images"] == 2
    assert report["quality_distribution"]["Manual review required"] == 2
    assert report["species_validation_summary"]["manual_validation_required_count"] == 2
    assert report["metrics"]["fid"]["status"] == "not_computed"
    assert report["metrics"]["kid"]["status"] == "not_computed"
    assert report["metrics"]["lpips"]["status"] == "not_configured"
    assert report["metrics"]["ssim"]["status"] == "measured"
    assert Path(report["report_path"]).is_file()
    for visual in (
        "original_vs_generated.png",
        "synthetic_quality_distribution.png",
        "species_quality_distribution.png",
        "illumination_distribution.png",
        "duplicate_detection_report.csv",
    ):
        assert (tmp_path / "reports" / visual).is_file()

    sidecar = json.loads(next((synthetic_root / "metadata").glob("*.json")).read_text())
    assert sidecar["quality_classification"] == "Manual review required"
    assert sidecar["species_validation"]["status"] == "manual_review_required"
    with (synthetic_root / "generation_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert all(row["species_validation_status"] == "manual_review_required" for row in rows)


def test_classifier_acceptance_mismatch_rejection_and_blur_rule(tmp_path):
    synthetic_root = _make_synthetic_root(tmp_path, count=3)
    sidecars = sorted((synthetic_root / "metadata").glob("*.json"))
    mismatch_record = json.loads(sidecars[0].read_text())
    mismatch_record["generated_image_id"] = "mismatch"
    mismatch_record["generated_image_path"] = mismatch_record[
        "generated_image_path"
    ].replace("generated-0", "generated-1")
    (synthetic_root / "images" / "generated-0.png").unlink()
    sidecars[0].write_text(json.dumps(mismatch_record), encoding="utf-8")

    report = evaluate_synthetic_dataset(
        synthetic_root,
        tmp_path / "reports",
        classifier=MockSpeciesClassifier(species="lion"),
        blur_variance_min=0.0,
        device="cpu",
    )

    mismatch = next(
        row for row in report["images"]
        if row["species_validation"]["status"] == "mismatch"
    )
    assert mismatch["quality_classification"] == "Rejected"


def test_real_night_distribution_uses_explicit_feature_and_lpips_plugins(tmp_path):
    synthetic_root = _make_synthetic_root(tmp_path, count=3)
    real_night = tmp_path / "real-night"
    real_night.mkdir()
    for index in range(3):
        _pattern(real_night / f"night-{index}.png", index + 20, (20, 25, 30))

    report = evaluate_synthetic_dataset(
        synthetic_root,
        tmp_path / "reports",
        classifier=MockSpeciesClassifier(),
        feature_extractor=MockFeatureExtractor(),
        lpips_metric=MockLPIPS(),
        real_night_dir=real_night,
        device="cpu",
        kid_subsets=2,
        kid_subset_size=2,
        phash_distance=0,
    )

    assert report["metrics"]["fid"]["status"] == "measured"
    assert report["metrics"]["kid"]["status"] == "measured"
    assert report["metrics"]["fid"]["reference_domain"] == "real_night"
    assert report["metrics"]["lpips"]["status"] == "measured"
    assert report["metrics"]["ssim"]["sample_count"] == 3
    assert report["quality_distribution"]["Accepted"] >= 1


def test_validation_cli_help():
    from scripts.validate_synthetic import main

    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0


def test_validation_cli_writes_requested_report(tmp_path):
    synthetic_root = _make_synthetic_root(tmp_path, count=1)
    report_dir = tmp_path / "cli-reports"

    exit_code = validate_synthetic_main(
        [
            "--synthetic-dir",
            str(synthetic_root),
            "--report-dir",
            str(report_dir),
            "--profile",
            "local",
            "--device",
            "cpu",
        ]
    )

    assert exit_code == 0
    report = json.loads(
        (report_dir / "synthetic_quality_report.json").read_text(encoding="utf-8")
    )
    assert report["quality_distribution"]["Manual review required"] == 1
