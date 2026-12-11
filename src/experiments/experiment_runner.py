"""Reproducible, leakage-safe real-versus-synthetic YOLO experiments."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import yaml

from src.experiments.experiment_config import (
    ExperimentConfig,
    ExperimentTrialConfig,
    epochs_for_budget,
    target_synthetic_count,
)
from src.experiments.experiment_tracker import (
    ExperimentTracker,
    bootstrap_mean_interval,
    paired_bootstrap_comparison,
)
from src.models.yolo_adapter import UltralyticsYOLOAdapter
from src.training.yolo_trainer import (
    YOLOTrainer,
    YOLOTrainingOptions,
    validate_real_detection_dataset,
)

logger = logging.getLogger(__name__)
_SPLITS = {"train": "train", "training": "train", "val": "validation", "valid": "validation", "validation": "validation", "test": "test"}
_IMAGE_METRICS = ("precision", "recall", "f1")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False, sort_keys=True)
            file.write("\n")
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _hash_files_and_config(
    config: ExperimentConfig,
    manifest_path: Path,
    dataset_yaml: Path,
    selected_rows: Sequence[dict[str, Any]],
) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(config.to_dict(), sort_keys=True).encode("utf-8"))
    digest.update(manifest_path.read_bytes())
    digest.update(dataset_yaml.read_bytes())
    for row in selected_rows:
        digest.update(
            "\0".join(
                (
                    str(row["image_path"]),
                    str(row["label_path"]),
                    str(row["source_kind"]),
                    str(row.get("source_image_id") or ""),
                    str(row.get("generated_image_id") or ""),
                )
            ).encode("utf-8")
        )
        for field in ("image_path", "label_path"):
            path = Path(row[field])
            stat = path.stat()
            digest.update(
                f"\0{field}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")
            )
            if field == "label_path":
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _normalized_domain(value: Any) -> str:
    normalized = str(value or "").strip().lower().replace("_", "-").replace(" ", "-")
    if normalized in {"nighttime", "night-time", "nocturnal"}:
        return "night"
    if normalized in {"daytime", "day-time", "diurnal"}:
        return "day"
    return normalized


def _read_prepared_dataset(
    data_yaml: Path,
    *,
    night_domain: str,
) -> tuple[dict[str, Any], Path, list[str], dict[str, list[dict[str, Any]]]]:
    info = validate_real_detection_dataset(
        data_yaml,
        evaluation_split="test",
        allow_synthetic_training=True,
    )
    document = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(document.get("path", ".")).expanduser()
    root = root.resolve() if root.is_absolute() else (data_yaml.parent / root).resolve()
    with (data_yaml.parent / "manifest.csv").open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)
        fields = list(reader.fieldnames or [])
        if not fields:
            raise ValueError("Prepared detector manifest has no header.")
        rows = list(reader)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for source_row in rows:
        row = dict(source_row)
        split = _SPLITS.get(str(row.get("split") or "").strip().lower())
        if split is None:
            raise ValueError(f"Unknown detector manifest split: {row.get('split')!r}.")
        row["split"] = split
        row["source_kind"] = str(row.get("source_kind") or "").strip().lower()
        row["image_path"] = _resolve_manifest_path(
            row.get("image_path"), data_yaml.parent, root
        )
        row["label_path"] = _resolve_manifest_path(
            row.get("label_path"), data_yaml.parent, root
        )
        grouped[split].append(row)

    real_train = [
        row for row in grouped["train"] if row["source_kind"] == "real"
    ]
    synthetic_train = [
        row for row in grouped["train"] if row["source_kind"] == "synthetic"
    ]
    real_validation = [
        row for row in grouped["validation"] if row["source_kind"] == "real"
    ]
    test_domain = _normalized_domain(night_domain)
    real_night_test = [
        row
        for row in grouped["test"]
        if row["source_kind"] == "real"
        and _normalized_domain(row.get("domain")) == test_domain
    ]
    if not real_train:
        raise ValueError("Experiment input has no real training images.")
    if not real_validation:
        raise ValueError("Experiment input has no real validation images.")
    if not real_night_test:
        domains = sorted(
            {str(row.get("domain") or "unknown") for row in grouped["test"]}
        )
        raise ValueError(
            f"No real test images have domain={night_domain!r}; detected test domains: "
            f"{domains}. Add explicit domain metadata before running experiments."
        )
    for row in real_night_test:
        if _normalized_domain(row.get("domain")) != test_domain:
            raise ValueError("Night-time test selection contains a non-night image.")
    if not info["class_names"]:
        raise ValueError("Prepared YOLO data.yaml has no object classes.")
    return info, root, fields, {
        "real_train": real_train,
        "synthetic_train": synthetic_train,
        "real_validation": real_validation,
        "real_night_test": real_night_test,
    }


def _resolve_manifest_path(
    value: str | None,
    manifest_directory: Path,
    dataset_root: Path,
) -> str:
    if not value:
        raise ValueError("Each experiment manifest row needs image and label paths.")
    path = Path(value).expanduser()
    resolved = path.resolve() if path.is_absolute() else (manifest_directory / path).resolve()
    try:
        resolved.relative_to(dataset_root)
    except ValueError as error:
        raise ValueError(
            "Prepared image and label paths must remain inside the configured dataset root."
        ) from error
    if not resolved.is_file():
        raise FileNotFoundError(f"Prepared experiment input is missing: {resolved}")
    return str(resolved)


def _write_trial_dataset(
    trial_dir: Path,
    *,
    dataset_root: Path,
    class_names: Sequence[str],
    manifest_fields: Sequence[str],
    train_rows: Sequence[dict[str, Any]],
    validation_rows: Sequence[dict[str, Any]],
    test_rows: Sequence[dict[str, Any]],
) -> tuple[Path, dict[str, int]]:
    trial_dir.mkdir(parents=True, exist_ok=True)
    split_rows = {
        "train": list(train_rows),
        "validation": list(validation_rows),
        "test": list(test_rows),
    }
    split_lists: dict[str, str] = {}
    split_counts: dict[str, int] = {}
    for split, rows in split_rows.items():
        list_path = trial_dir / f"{split}_images.txt"
        image_paths = sorted({row["image_path"] for row in rows})
        if len(image_paths) != len(rows):
            raise ValueError(f"Duplicate image in the {split} experiment partition.")
        if not image_paths:
            raise ValueError(f"Experiment {split} partition must not be empty.")
        list_path.write_text("\n".join(image_paths) + "\n", encoding="utf-8")
        split_lists[split] = str(list_path.resolve())
        split_counts[split] = len(image_paths)

    manifest_path = trial_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=manifest_fields)
        writer.writeheader()
        for split, rows in split_rows.items():
            for row in rows:
                record = {field: row.get(field, "") for field in manifest_fields}
                record["image_path"] = row["image_path"]
                record["label_path"] = row["label_path"]
                record["split"] = split
                record["source_kind"] = row["source_kind"]
                writer.writerow(record)

    yaml_path = trial_dir / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset_root.resolve()),
                "train": split_lists["train"],
                "val": split_lists["validation"],
                "test": split_lists["test"],
                "names": list(class_names),
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return yaml_path, split_counts


def _read_ground_truth(label_path: str | Path, width: int, height: int) -> list[dict[str, Any]]:
    ground_truth = []
    with Path(label_path).open("r", encoding="utf-8") as file:
        for line in file:
            fields = line.split()
            if not fields:
                continue
            class_id = int(fields[0])
            center_x, center_y, box_width, box_height = map(float, fields[1:])
            ground_truth.append(
                {
                    "class_id": class_id,
                    "x1": (center_x - box_width / 2) * width,
                    "y1": (center_y - box_height / 2) * height,
                    "x2": (center_x + box_width / 2) * width,
                    "y2": (center_y + box_height / 2) * height,
                }
            )
    return ground_truth


def _iou(first: dict[str, Any], second: dict[str, Any]) -> float:
    x1 = max(first["x1"], second["x1"])
    y1 = max(first["y1"], second["y1"])
    x2 = min(first["x2"], second["x2"])
    y2 = min(first["y2"], second["y2"])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first["x2"] - first["x1"]) * max(
        0.0, first["y2"] - first["y1"]
    )
    second_area = max(0.0, second["x2"] - second["x1"]) * max(
        0.0, second["y2"] - second["y1"]
    )
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _score_image(
    ground_truth: Sequence[dict[str, Any]],
    predictions: Sequence[dict[str, Any]],
    *,
    iou_threshold: float,
) -> dict[str, Any]:
    used_ground_truth: set[int] = set()
    true_positives = 0
    for prediction in sorted(
        predictions,
        key=lambda item: float(item.get("confidence", 0.0)),
        reverse=True,
    ):
        candidates = [
            (index, _iou(prediction, truth))
            for index, truth in enumerate(ground_truth)
            if index not in used_ground_truth
            and truth["class_id"] == prediction["class_id"]
        ]
        if candidates:
            best_index, overlap = max(candidates, key=lambda item: item[1])
            if overlap >= iou_threshold:
                used_ground_truth.add(best_index)
                true_positives += 1
    false_positives = len(predictions) - true_positives
    false_negatives = len(ground_truth) - true_positives
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else None
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if recall is not None and precision + recall
        else (0.0 if recall is not None else None)
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def _per_image_evaluation(
    test_rows: Sequence[dict[str, Any]],
    predictions: Iterable[dict[str, Any]],
    *,
    class_names: Sequence[str],
    iou_threshold: float,
    dataset_root: Path,
) -> list[dict[str, Any]]:
    prediction_by_path: dict[str, list[dict[str, Any]]] = {}
    for item in predictions:
        path = os.path.normcase(str(Path(item["image_path"]).resolve()))
        if path in prediction_by_path:
            raise ValueError(f"YOLO returned duplicate predictions for {path}.")
        prediction_by_path[path] = list(item.get("detections", []))
    records: list[dict[str, Any]] = []
    for row in sorted(test_rows, key=lambda item: item["image_path"]):
        image_path = Path(row["image_path"])
        key = os.path.normcase(str(image_path.resolve()))
        if key not in prediction_by_path:
            raise ValueError(f"YOLO did not return predictions for {image_path}.")
        from PIL import Image

        with Image.open(image_path) as image:
            width, height = image.size
        ground_truth = _read_ground_truth(row["label_path"], width, height)
        predicted = prediction_by_path[key]
        overall = _score_image(
            ground_truth,
            predicted,
            iou_threshold=iou_threshold,
        )
        per_species: dict[str, Any] = {}
        class_ids = sorted({box["class_id"] for box in ground_truth})
        for class_id in class_ids:
            species_ground_truth = [
                box for box in ground_truth if box["class_id"] == class_id
            ]
            species_predictions = [
                box for box in predicted if box["class_id"] == class_id
            ]
            per_species[class_names[class_id]] = _score_image(
                species_ground_truth,
                species_predictions,
                iou_threshold=iou_threshold,
            )
        records.append(
            {
                "image_id": image_path.relative_to(dataset_root).as_posix(),
                "domain": row.get("domain") or "unknown",
                "species": [class_names[class_id] for class_id in class_ids],
                **overall,
                "per_species": per_species,
            }
        )
    if len(prediction_by_path) != len(records):
        extra = sorted(set(prediction_by_path) - {
            os.path.normcase(str(Path(row["image_path"]).resolve()))
            for row in test_rows
        })
        if extra:
            raise ValueError(f"YOLO returned predictions for unexpected image(s): {extra[:5]}")
    return records


def _macro_intervals(
    records: Sequence[dict[str, Any]],
    *,
    config: ExperimentConfig,
    seed_offset: int = 0,
) -> dict[str, Any]:
    return {
        metric: bootstrap_mean_interval(
            [row.get(metric) for row in records],
            iterations=config.bootstrap_iterations,
            confidence_level=config.confidence_level,
            seed=config.seed + seed_offset + index,
        )
        for index, metric in enumerate(_IMAGE_METRICS)
    }


class ExperimentRunner:
    """Prepare common partitions and run/resume each configured ratio experiment."""

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        trainer_factory: Callable[[YOLOTrainingOptions], Any] = YOLOTrainer,
        adapter_factory: Callable[..., Any] = UltralyticsYOLOAdapter,
    ):
        config.validate()
        self.config = config
        self.trainer_factory = trainer_factory
        self.adapter_factory = adapter_factory

    def _build_plan(self) -> tuple[dict[str, Any], ExperimentTracker]:
        data_yaml = self.config.data_yaml.expanduser().resolve()
        if not data_yaml.is_file():
            raise FileNotFoundError(f"Prepared YOLO data.yaml not found: {data_yaml}")
        info, root, manifest_fields, partitions = _read_prepared_dataset(
            data_yaml,
            night_domain=self.config.night_domain,
        )
        real_train = partitions["real_train"]
        synthetic_pool = sorted(
            partitions["synthetic_train"],
            key=lambda row: (
                str(row.get("generated_image_id") or ""),
                row["image_path"],
            ),
        )
        random.Random(self.config.seed).shuffle(synthetic_pool)
        maximum_requested = max(
            target_synthetic_count(len(real_train), trial.synthetic_ratio)
            for trial in self.config.trials
        )
        if maximum_requested > len(synthetic_pool):
            raise ValueError(
                f"Configured ratios need {maximum_requested} eligible synthetic training "
                f"images, but the prepared dataset has only {len(synthetic_pool)}."
            )
        trial_plans: list[dict[str, Any]] = []
        for trial in self.config.trials:
            synthetic_count = target_synthetic_count(
                len(real_train),
                trial.synthetic_ratio,
            )
            selected = synthetic_pool[:synthetic_count]
            epochs, updates = epochs_for_budget(
                len(real_train),
                synthetic_count,
                batch_size=self.config.batch_size,
                baseline_epochs=self.config.epochs,
                policy=self.config.budget_policy,
            )
            selected_rows = real_train + selected
            trial_plans.append(
                {
                    "experiment": trial.name,
                    "synthetic_ratio_target": float(trial.synthetic_ratio),
                    "real_training_count": len(real_train),
                    "synthetic_count": synthetic_count,
                    "synthetic_ratio_realized": synthetic_count / len(real_train),
                    "training_epochs": epochs,
                    "expected_optimizer_steps": updates,
                    "selected_synthetic_hash": hashlib.sha256(
                        "\n".join(
                            str(
                                row.get("generated_image_id")
                                or row["image_path"]
                            )
                            for row in selected
                        ).encode("utf-8")
                    ).hexdigest(),
                    "selected_image_hash": hashlib.sha256(
                        "\n".join(
                            row["image_path"]
                            for row in selected_rows
                        ).encode("utf-8")
                    ).hexdigest(),
                }
            )
        manifest_path = data_yaml.parent / "manifest.csv"
        plan_hash = _hash_files_and_config(
            self.config,
            manifest_path,
            data_yaml,
            real_train + synthetic_pool + partitions["real_validation"] + partitions["real_night_test"],
        )
        tracker = ExperimentTracker(self.config.output_dir, plan_hash=plan_hash)
        plan = {
            "plan_hash": plan_hash,
            "data_yaml": str(data_yaml),
            "dataset_root": str(root),
            "class_names": info["class_names"],
            "fixed_partitions": {
                "real_training_count": len(real_train),
                "real_validation_count": len(partitions["real_validation"]),
                "real_night_test_count": len(partitions["real_night_test"]),
                "real_train_hash": hashlib.sha256(
                    "\n".join(sorted(row["image_path"] for row in real_train)).encode("utf-8")
                ).hexdigest(),
                "validation_hash": hashlib.sha256(
                    "\n".join(
                        sorted(row["image_path"] for row in partitions["real_validation"])
                    ).encode("utf-8")
                ).hexdigest(),
                "night_test_hash": hashlib.sha256(
                    "\n".join(
                        sorted(row["image_path"] for row in partitions["real_night_test"])
                    ).encode("utf-8")
                ).hexdigest(),
            },
            "synthetic_pool_count": len(synthetic_pool),
            "budget_policy": self.config.budget_policy,
            "common_training_controls": {
                "model": self.config.model,
                "image_size": self.config.image_size,
                "batch_size": self.config.batch_size,
                "seed": self.config.seed,
                "amp": self.config.amp,
                "device": self.config.device,
                "model_output_dir": str(
                    self.config.model_output_dir
                    or (self.config.output_dir / "models")
                ),
            },
            "trials": trial_plans,
        }
        _atomic_json(self.config.output_dir / "resolved_experiment_plan.json", plan)
        return {
            "info": info,
            "root": root,
            "manifest_fields": manifest_fields,
            "partitions": partitions,
            "synthetic_pool": synthetic_pool,
            "plan": plan,
            "trial_plans": trial_plans,
        }, tracker

    def dry_run(self) -> dict[str, Any]:
        plan, _ = self._build_plan()
        return plan["plan"]

    def run(self) -> list[dict[str, Any]]:
        prepared, tracker = self._build_plan()
        config = self.config
        partitions = prepared["partitions"]
        results: list[dict[str, Any]] = []
        for trial, trial_plan in zip(config.trials, prepared["trial_plans"]):
            cached = tracker.completed_result(trial.name)
            if cached is not None:
                results.append(cached)
                logger.info("Using completed experiment %s from its saved report.", trial.name)
                continue
            tracker.status(trial.name, "running")
            try:
                result = self._run_trial(
                    trial,
                    trial_plan,
                    prepared,
                )
                result_path = (
                    config.output_dir / "trials" / trial.name / "trial_result.json"
                )
                _atomic_json(result_path, result)
                tracker.complete(trial.name, result_path)
                results.append(result)
                self._write_partial_outputs(results)
            except Exception as error:
                tracker.status(trial.name, "failed", error=str(error))
                raise

        comparisons = self._comparisons(results)
        tracker.write_results(results, comparisons)
        return results

    def _run_trial(
        self,
        trial: ExperimentTrialConfig,
        trial_plan: dict[str, Any],
        prepared: dict[str, Any],
    ) -> dict[str, Any]:
        config = self.config
        partitions = prepared["partitions"]
        synthetic_rows = prepared["synthetic_pool"][
            : trial_plan["synthetic_count"]
        ]
        train_rows = partitions["real_train"] + synthetic_rows
        trial_dir = config.output_dir / "trials" / trial.name
        data_yaml, split_counts = _write_trial_dataset(
            trial_dir,
            dataset_root=prepared["root"],
            class_names=prepared["info"]["class_names"],
            manifest_fields=prepared["manifest_fields"],
            train_rows=train_rows,
            validation_rows=partitions["real_validation"],
            test_rows=partitions["real_night_test"],
        )
        project_dir = config.model_output_dir or (config.output_dir / "models")
        report_path = trial_dir / "detection_metrics.json"
        options = YOLOTrainingOptions(
            data_yaml=data_yaml,
            project_dir=project_dir,
            run_name=trial.name,
            report_path=report_path,
            model=config.model,
            pretrained=config.pretrained,
            pretrained_weights=config.pretrained_weights,
            image_size=config.image_size,
            batch_size=config.batch_size,
            epochs=trial_plan["training_epochs"],
            workers=config.workers,
            patience=config.patience,
            save_period=config.save_period,
            close_mosaic=config.close_mosaic,
            amp=config.amp,
            device=config.device,
            seed=config.seed,
            deterministic=config.deterministic,
            evaluation_split="test",
            conf=config.evaluation_confidence,
            iou=config.evaluation_iou,
            max_det=config.evaluation_max_det,
            resume=config.resume,
            allow_synthetic_training=True,
            night_only_test=True,
        )
        detection_report = self.trainer_factory(options).train()
        predictor = self.adapter_factory(
            str(detection_report["checkpoints"]["best"])
        )
        predictions = predictor.predict(
            detection_report["checkpoints"]["best"],
            [row["image_path"] for row in partitions["real_night_test"]],
            image_size=config.image_size,
            batch_size=config.batch_size,
            device=detection_report["training"]["device"],
            confidence=config.prediction_confidence,
            iou=config.evaluation_iou,
        )
        per_image = _per_image_evaluation(
            partitions["real_night_test"],
            predictions,
            class_names=prepared["info"]["class_names"],
            iou_threshold=config.match_iou,
            dataset_root=prepared["root"],
        )
        sample_path = trial_dir / "per_image_metrics.json"
        _atomic_json(
            sample_path,
            {
                "experiment": trial.name,
                "domain": config.night_domain,
                "confidence_threshold": config.prediction_confidence,
                "iou_threshold": config.match_iou,
                "images": per_image,
            },
        )
        night_per_image = _macro_intervals(
            per_image,
            config=config,
            seed_offset=int.from_bytes(
                hashlib.sha256(trial.name.encode("utf-8")).digest()[:4],
                "big",
            ),
        )
        report_metrics = {
            key: detection_report.get(key)
            for key in (
                "precision",
                "recall",
                "f1",
                "map50",
                "map50_95",
                "per_class",
                "metric_status",
            )
        }
        return {
            "experiment": trial.name,
            "synthetic_ratio_target": float(trial.synthetic_ratio),
            "synthetic_count": trial_plan["synthetic_count"],
            "real_training_count": trial_plan["real_training_count"],
            "synthetic_ratio_realized": trial_plan["synthetic_ratio_realized"],
            "training_budget": {
                "policy": config.budget_policy,
                "epochs": trial_plan["training_epochs"],
                "expected_optimizer_steps": trial_plan["expected_optimizer_steps"],
                "image_size": config.image_size,
                "batch_size": config.batch_size,
            },
            "controls": {
                "model": config.model,
                "seed": config.seed,
                "deterministic": config.deterministic,
                "amp": config.amp,
                "evaluation_split": "real_night_test",
                "evaluation_confidence": config.evaluation_confidence,
                "prediction_confidence": config.prediction_confidence,
                "paired_match_iou": config.match_iou,
            },
            "split_counts": split_counts,
            "class_names": prepared["info"]["class_names"],
            "night_time": {
                "domain": config.night_domain,
                "test_count": len(per_image),
                "aggregate_metrics": report_metrics,
                "per_image_macro": night_per_image,
                "confidence_threshold": config.prediction_confidence,
                "iou_threshold": config.match_iou,
                "species_wise_metrics": detection_report.get("per_class", []),
            },
            "detection_metrics": report_metrics,
            "metrics_report": str(report_path.resolve()),
            "sample_metrics": str(sample_path.resolve()),
            "checkpoints": detection_report["checkpoints"],
        }

    def _write_partial_outputs(self, results: Sequence[dict[str, Any]]) -> None:
        comparisons = self._comparisons(results)
        if results:
            tracker = ExperimentTracker(
                self.config.output_dir,
                plan_hash=json.loads(
                    (self.config.output_dir / "resolved_experiment_plan.json").read_text(
                        encoding="utf-8"
                    )
                )["plan_hash"],
            )
            tracker.write_results(results, comparisons)

    def _comparisons(
        self,
        results: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        baseline = next(
            (
                result
                for result in results
                if result["synthetic_ratio_target"] == 0
            ),
            None,
        )
        if baseline is None:
            return {}
        baseline_records = json.loads(
            Path(baseline["sample_metrics"]).read_text(encoding="utf-8")
        )["images"]
        comparisons: dict[str, Any] = {}
        for result in results:
            if result is baseline:
                continue
            candidate_records = json.loads(
                Path(result["sample_metrics"]).read_text(encoding="utf-8")
            )["images"]
            comparisons[result["experiment"]] = paired_bootstrap_comparison(
                baseline_records,
                candidate_records,
                iterations=self.config.bootstrap_iterations,
                confidence_level=self.config.confidence_level,
                seed=self.config.seed,
            )
        return comparisons
