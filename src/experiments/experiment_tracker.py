"""Persistence, paired bootstrap analysis, CSV summaries, and comparison plots."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np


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


def _finite_values(values: Sequence[Any]) -> np.ndarray:
    result: list[float] = []
    for value in values:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if math.isfinite(number):
                result.append(number)
    return np.asarray(result, dtype=float)


def bootstrap_mean_interval(
    values: Sequence[Any],
    *,
    iterations: int,
    confidence_level: float,
    seed: int,
) -> dict[str, Any]:
    finite = _finite_values(values)
    if finite.size == 0:
        return {
            "mean": None,
            "lower": None,
            "upper": None,
            "sample_count": 0,
            "confidence_level": confidence_level,
            "method": "paired-image bootstrap percentile interval",
        }
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, finite.size, size=(iterations, finite.size))
    draws = finite[indices].mean(axis=1)
    alpha = (1 - confidence_level) / 2
    lower, upper = np.quantile(draws, (alpha, 1 - alpha))
    return {
        "mean": float(finite.mean()),
        "lower": float(lower),
        "upper": float(upper),
        "sample_count": int(finite.size),
        "confidence_level": confidence_level,
        "method": "paired-image bootstrap percentile interval",
    }


def _effect_label(lower: float, upper: float) -> str:
    if lower > 0:
        return "improved"
    if upper < 0:
        return "reduced"
    return "no_clear_change"


def paired_bootstrap_comparison(
    baseline_records: Sequence[dict[str, Any]],
    candidate_records: Sequence[dict[str, Any]],
    *,
    metrics: Sequence[str] = ("precision", "recall", "f1"),
    iterations: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    baseline = {str(row["image_id"]): row for row in baseline_records}
    candidate = {str(row["image_id"]): row for row in candidate_records}
    if len(baseline) != len(baseline_records) or len(candidate) != len(candidate_records):
        raise ValueError("Per-image metrics contain duplicate image IDs.")
    if baseline.keys() != candidate.keys():
        raise ValueError(
            "Paired comparisons require exactly the same held-out image IDs."
        )
    image_ids = sorted(baseline)
    comparisons: dict[str, Any] = {}
    for metric_index, metric in enumerate(metrics):
        pairs = [
            (
                float(baseline[image_id][metric]),
                float(candidate[image_id][metric]),
            )
            for image_id in image_ids
            if isinstance(baseline[image_id].get(metric), (int, float))
            and not isinstance(baseline[image_id].get(metric), bool)
            and math.isfinite(float(baseline[image_id][metric]))
            and isinstance(candidate[image_id].get(metric), (int, float))
            and not isinstance(candidate[image_id].get(metric), bool)
            and math.isfinite(float(candidate[image_id][metric]))
        ]
        if not pairs:
            comparisons[metric] = {
                "sample_count": 0,
                "mean_difference": None,
                "confidence_interval": None,
                "p_value_two_sided": None,
                "effect": "not_available",
            }
            continue
        differences = np.asarray(
            [candidate_value - baseline_value for baseline_value, candidate_value in pairs],
            dtype=float,
        )
        rng = np.random.default_rng(seed + metric_index)
        indices = rng.integers(
            0,
            differences.size,
            size=(iterations, differences.size),
        )
        draws = differences[indices].mean(axis=1)
        alpha = (1 - confidence_level) / 2
        lower, upper = np.quantile(draws, (alpha, 1 - alpha))
        p_value = min(
            1.0,
            2
            * min(
                float(np.mean(draws <= 0)),
                float(np.mean(draws >= 0)),
            ),
        )
        comparisons[metric] = {
            "sample_count": int(differences.size),
            "mean_difference": float(differences.mean()),
            "confidence_interval": {
                "lower": float(lower),
                "upper": float(upper),
                "confidence_level": confidence_level,
                "method": "paired-image bootstrap percentile interval",
            },
            "p_value_two_sided": p_value,
            "effect": _effect_label(float(lower), float(upper)),
        }
    return {
        "paired_on": "real night-time test image",
        "image_count": len(image_ids),
        "metrics": comparisons,
        "interpretation_note": (
            "No-clear-change means the bootstrap interval includes zero; it does not "
            "establish statistical equivalence. Small test sets can yield unstable "
            "or degenerate intervals."
        ),
    }


class ExperimentTracker:
    """Track resumable trial state and publish results from completed evaluations."""

    CSV_FIELDS = (
        "experiment",
        "synthetic_ratio_target",
        "synthetic_count",
        "real_training_count",
        "synthetic_ratio_realized",
        "training_epochs",
        "expected_optimizer_steps",
        "night_test_count",
        "precision",
        "recall",
        "f1",
        "map50",
        "map50_95",
        "night_macro_precision",
        "night_macro_recall",
        "night_macro_f1",
        "night_macro_f1_ci_lower",
        "night_macro_f1_ci_upper",
        "per_class_metrics",
        "metrics_report",
    )

    def __init__(self, output_dir: str | Path, *, plan_hash: str):
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.output_dir / "experiment_state.json"
        if self.state_path.is_file():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if state.get("plan_hash") != plan_hash:
                raise ValueError(
                    "Experiment configuration or dataset manifest changed since this "
                    "output directory was created. Choose a new output directory."
                )
            self.state = state
        else:
            self.state = {"plan_hash": plan_hash, "trials": {}}
            self._save_state()

    def _save_state(self) -> None:
        _atomic_json(self.state_path, self.state)

    def status(self, experiment: str, status: str, *, error: str | None = None) -> None:
        if status not in {"pending", "running", "completed", "failed"}:
            raise ValueError(f"Unsupported experiment status: {status!r}.")
        entry = self.state["trials"].setdefault(experiment, {})
        entry["status"] = status
        entry["error"] = error
        self._save_state()

    def complete(self, experiment: str, result_path: Path) -> None:
        entry = self.state["trials"].setdefault(experiment, {})
        entry["status"] = "completed"
        entry["error"] = None
        entry["result_path"] = str(result_path.resolve())
        self._save_state()

    def completed_result(self, experiment: str) -> dict[str, Any] | None:
        entry = self.state["trials"].get(experiment, {})
        result_path = entry.get("result_path")
        if entry.get("status") != "completed" or not result_path:
            return None
        path = Path(result_path)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def write_results(
        self,
        results: Sequence[dict[str, Any]],
        comparisons: dict[str, Any],
    ) -> None:
        rows: list[dict[str, Any]] = []
        for result in results:
            metrics = result["detection_metrics"]
            night = result["night_time"]
            macro = night["per_image_macro"]
            f1_interval = macro["f1"]
            rows.append(
                {
                    "experiment": result["experiment"],
                    "synthetic_ratio_target": result["synthetic_ratio_target"],
                    "synthetic_count": result["synthetic_count"],
                    "real_training_count": result["real_training_count"],
                    "synthetic_ratio_realized": result["synthetic_ratio_realized"],
                    "training_epochs": result["training_budget"]["epochs"],
                    "expected_optimizer_steps": result["training_budget"][
                        "expected_optimizer_steps"
                    ],
                    "night_test_count": night["test_count"],
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"),
                    "f1": metrics.get("f1"),
                    "map50": metrics.get("map50"),
                    "map50_95": metrics.get("map50_95"),
                    "night_macro_precision": macro["precision"]["mean"],
                    "night_macro_recall": macro["recall"]["mean"],
                    "night_macro_f1": f1_interval["mean"],
                    "night_macro_f1_ci_lower": f1_interval["lower"],
                    "night_macro_f1_ci_upper": f1_interval["upper"],
                    "per_class_metrics": json.dumps(
                        metrics.get("per_class", []),
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    "metrics_report": result["metrics_report"],
                }
            )
        csv_path = self.output_dir / "experiment_results.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".experiment_results.",
            suffix=".tmp",
            dir=csv_path.parent,
            text=True,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=self.CSV_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temporary_name, csv_path)
        finally:
            Path(temporary_name).unlink(missing_ok=True)
        _atomic_json(
            self.output_dir / "experiment_comparison.json",
            {
                "results": list(results),
                "comparisons_vs_real_only": comparisons,
            },
        )
        self._write_plot(results)

    def _write_plot(self, results: Sequence[dict[str, Any]]) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError as error:
            raise RuntimeError(
                "matplotlib is required to generate experiment comparison graphs."
            ) from error
        labels = [result["experiment"] for result in results]
        x = np.arange(len(labels), dtype=float)
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for metric, title in (
            ("map50", "Night-test mAP@50"),
            ("map50_95", "Night-test mAP@50-95"),
        ):
            values = [
                result["detection_metrics"].get(metric)
                for result in results
            ]
            valid = [
                (index, float(value))
                for index, value in enumerate(values)
                if isinstance(value, (int, float))
                and math.isfinite(float(value))
            ]
            if valid:
                indices, heights = zip(*valid)
                axes[0].bar(
                    np.asarray(indices) + (-0.18 if metric == "map50" else 0.18),
                    heights,
                    width=0.36,
                    label=metric,
                )
        axes[0].set_title("Detection metrics")
        axes[0].set_ylabel("Score")
        axes[0].set_xticks(x, labels, rotation=20, ha="right")
        if any(
            result["detection_metrics"].get(metric) is not None
            for result in results
            for metric in ("map50", "map50_95")
        ):
            axes[0].legend()
        f1_values = [
            result["night_time"]["per_image_macro"]["f1"]["mean"]
            for result in results
        ]
        f1_errors = [
            [
                max(
                    0.0,
                    result["night_time"]["per_image_macro"]["f1"]["mean"]
                    - result["night_time"]["per_image_macro"]["f1"]["lower"],
                )
                if result["night_time"]["per_image_macro"]["f1"]["mean"] is not None
                and result["night_time"]["per_image_macro"]["f1"]["lower"] is not None
                else 0.0,
                max(
                    0.0,
                    result["night_time"]["per_image_macro"]["f1"]["upper"]
                    - result["night_time"]["per_image_macro"]["f1"]["mean"],
                )
                if result["night_time"]["per_image_macro"]["f1"]["mean"] is not None
                and result["night_time"]["per_image_macro"]["f1"]["upper"] is not None
                else 0.0,
            ]
            for result in results
        ]
        valid_f1 = [
            (index, float(value), f1_errors[index])
            for index, value in enumerate(f1_values)
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        ]
        if valid_f1:
            indices, heights, errors = zip(*valid_f1)
            axes[1].bar(
                indices,
                heights,
                yerr=np.asarray(errors).T,
                capsize=4,
            )
        axes[1].set_title("Night-test image-macro F1 (paired bootstrap CI)")
        axes[1].set_ylabel("Score at configured confidence/IoU")
        axes[1].set_xticks(x, labels, rotation=20, ha="right")
        figure.tight_layout()
        plot_path = self.output_dir / "performance_comparison.png"
        figure.savefig(plot_path, dpi=160)
        plt.close(figure)
