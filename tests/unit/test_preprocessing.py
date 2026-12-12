import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.prepare_dataset import main as prepare_dataset_main
from src.data.cyclegan_dataset import (
    CycleGANUnpairedDataset,
    prepare_cyclegan_dataset,
)
from src.data.dataset_splitter import DatasetSplitError, split_dataset
from src.data.preprocessor import (
    ImagePreprocessor,
    preprocess_records,
)


@pytest.fixture
def artificial_wildlife_dataset(tmp_path):
    root = tmp_path / "source"
    records = []
    for domain in ("day", "night"):
        for index in range(4):
            image_path = root / domain / f"animal-{index}.png"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new(
                "RGB",
                (32, 20),
                (30 + index * 30, 80 if domain == "day" else 15, 20),
            ).save(image_path)
            records.append(
                {
                    "image_path": image_path.relative_to(root).as_posix(),
                    "species": f"species-{index % 2}",
                    "domain": domain,
                    "capture_sequence": f"{domain}-sequence-{index}",
                }
            )
    return root, records


def _record(path, sequence, *, domain="day", checksum=None):
    return {
        "image_path": path,
        "capture_sequence": sequence,
        "domain": domain,
        "checksum": checksum or hashlib.sha256(path.encode()).hexdigest(),
        "is_valid": True,
    }


def test_rgb_conversion_resizing_and_normalization():
    grayscale = Image.new("L", (20, 10), 128)
    preprocessor = ImagePreprocessor(
        resolution=20,
        resize_mode="letterbox",
        normalization="zero_one",
    )

    pixels = preprocessor.process_image(grayscale)

    assert pixels.shape == (20, 20, 3)
    assert pixels.dtype == np.float32
    assert np.allclose(pixels[10, 10], 128 / 255)
    assert np.all(pixels[0, :, :] == 0)

    normalized = ImagePreprocessor(
        resolution=8, normalization="minus_one_one"
    ).process_image(Image.new("RGB", (4, 4), (255, 0, 0)))
    assert np.allclose(normalized[0, 0], [1, -1, -1])


def test_preprocessing_cache_and_source_read_only(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGBA", (30, 12), (200, 30, 40, 100)).save(source)
    original_bytes = source.read_bytes()
    preprocessor = ImagePreprocessor(
        resolution=16,
        cache_enabled=True,
        cache_dir=tmp_path / "cache",
    )

    first = preprocessor.process_path(source)
    second = preprocessor.process_path(source)

    assert np.array_equal(first, second)
    assert first.shape == (16, 16, 3)
    assert len(list((tmp_path / "cache").glob("*.npy"))) == 1
    assert source.read_bytes() == original_bytes
    with pytest.raises(ValueError, match="overwrite"):
        preprocessor.save_processed(source, source)


def test_group_splits_are_reproducible_and_keep_sequences_together():
    records = [
        _record(
            f"image-{index}.jpg",
            f"sequence-{index // 2}",
            checksum="duplicate-content" if index in {0, 10} else None,
        )
        for index in range(12)
    ]
    fractions = {"train": 0.5, "validation": 0.25, "test": 0.25}

    first = split_dataset(records, fractions=fractions, seed=19)
    second = split_dataset(list(reversed(records)), fractions=fractions, seed=19)

    by_path = {
        record["image_path"]: record["dataset_split"] for record in first["records"]
    }
    assert by_path == {
        record["image_path"]: record["dataset_split"] for record in second["records"]
    }
    for index in range(6):
        assert by_path[f"image-{index * 2}.jpg"] == by_path[
            f"image-{index * 2 + 1}.jpg"
        ]
    assert by_path["image-0.jpg"] == by_path["image-10.jpg"]
    assert set(first["images_by_split"]) == {"train", "validation", "test"}


def test_synthetic_images_are_train_only_and_cannot_follow_held_out_sources():
    sources = [_record(f"image-{index}.jpg", f"sequence-{index}") for index in range(8)]
    split = split_dataset(sources, seed=7)
    validation_source = next(
        row for row in split["records"] if row["dataset_split"] == "validation"
    )
    train_source = next(
        row for row in split["records"] if row["dataset_split"] == "train"
    )

    with pytest.raises(DatasetSplitError, match="validation/test"):
        split_dataset(
            sources
            + [
                {
                    "image_path": "synthetic/held-out.png",
                    "is_synthetic": True,
                    "source_image_path": validation_source["image_path"],
                }
            ],
            seed=7,
        )

    with_synthetic = split_dataset(
        sources
        + [
            {
                "image_path": "synthetic/train.png",
                "is_synthetic": True,
                "source_image_path": train_source["image_path"],
            }
        ],
        seed=7,
    )
    synthetic = next(
        row for row in with_synthetic["records"] if row.get("is_synthetic")
    )
    assert synthetic["dataset_split"] == "train"


def test_cyclegan_folders_species_manifest_and_unpaired_loading(tmp_path):
    processed_root = tmp_path / "processed"
    records = []
    for domain in ("day", "night"):
        relative = f"train/{domain}/source.png"
        processed_path = processed_root / relative
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (12, 12), (240, 20, 10) if domain == "day" else (10, 10, 30)).save(
            processed_path
        )
        records.append(
            {
                "image_path": f"original/{domain}.png",
                "processed_image_path": relative,
                "processing_status": "processed",
                "dataset_split": "train",
                "domain": domain,
                "species": "elephant",
            }
        )

    output = tmp_path / "cyclegan"
    result = prepare_cyclegan_dataset(records, processed_root, output)
    dataset = CycleGANUnpairedDataset(
        records, processed_root, preprocessor=ImagePreprocessor(resolution=8)
    )
    sample = dataset[0]

    assert result["counts"]["trainA"] == result["counts"]["trainB"] == 1
    assert (output / "trainA" / "source.png").is_file()
    assert (output / "trainB" / "source.png").is_file()
    assert all(
        (output / name).is_dir()
        for name in ("trainA", "trainB", "valA", "valB", "testA", "testB")
    )
    assert sample["A"].shape == sample["B"].shape == (8, 8, 3)
    with (output / "species_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))
    assert {row["species"] for row in rows} == {"elephant"}


def test_prepare_dataset_cli_end_to_end_and_keeps_source_unchanged(
    artificial_wildlife_dataset, tmp_path
):
    source_root, records = artificial_wildlife_dataset
    metadata_rows = ["image_path,species,domain,capture_sequence"]
    for record in records:
        metadata_rows.append(
            ",".join(
                record[field]
                for field in ("image_path", "species", "domain", "capture_sequence")
            )
        )
    (source_root / "metadata.csv").write_text(
        "\n".join(metadata_rows) + "\n", encoding="utf-8"
    )
    original_hashes = {
        path.relative_to(source_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_root.rglob("*.png")
    }
    output_root = tmp_path / "prepared"

    exit_code = prepare_dataset_main(
        [
            "--profile",
            "local",
            "--input",
            str(source_root),
            "--output",
            str(output_root),
            "--resolution",
            "24",
            "--train-fraction",
            "0.75",
            "--validation-fraction",
            "0.25",
            "--test-fraction",
            "0",
            "--images-only",
        ]
    )

    assert exit_code == 0
    summary = json.loads(
        (output_root / "preprocessing_summary.json").read_text(encoding="utf-8")
    )
    assert summary["preprocessed_count"] == 8
    assert summary["rejected_count"] == 0
    assert len(list((output_root / "images").rglob("*.png"))) == 8
    with (output_root / "preprocessed_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))
    assert all(row["capture_sequence"] for row in rows)
    assert original_hashes == {
        path.relative_to(source_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_root.rglob("*.png")
    }


def test_preprocess_rejects_output_inside_original_dataset(artificial_wildlife_dataset):
    source_root, records = artificial_wildlife_dataset
    preprocessor = ImagePreprocessor(resolution=8)

    with pytest.raises(ValueError, match="outside the source dataset"):
        preprocess_records(
            records,
            source_root,
            source_root / "processed",
            preprocessor,
        )


def test_corrupt_image_is_rejected_by_preprocessor(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    (root / "broken.jpg").write_bytes(b"not an image")
    preprocessor = ImagePreprocessor(resolution=8)

    result = preprocess_records(
        [
            {
                "image_path": "broken.jpg",
                "dataset_split": "train",
                "domain": "day",
            }
        ],
        root,
        tmp_path / "processed",
        preprocessor,
    )

    assert result["rejected_count"] == 1
    assert result["records"][0]["processing_status"] == "invalid"
