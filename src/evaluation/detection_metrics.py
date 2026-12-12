"""Extract verifiable object-detection metrics from evaluation results."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _python_scalar(value: Any) -> float | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, RuntimeError):
            return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _array(value: Any) -> np.ndarray:
    if value is None:
        return np.asarray([])
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    try:
        return np.asarray(value)
    except (TypeError, ValueError):
        return np.asarray([])


def _metric_value(
    box_metrics: Any,
    result_dict: dict[str, Any],
    attribute: str,
    result_key: str,
) -> float | None:
    value = getattr(box_metrics, attribute, None) if box_metrics is not None else None
    result = _python_scalar(value)
    if result is None:
        result = _python_scalar(result_dict.get(result_key))
    return result


def _class_names(
    names: Any,
    configured_names: list[str] | tuple[str, ...],
) -> dict[int, str]:
    if isinstance(names, dict):
        resolved: dict[int, str] = {}
        for key, value in names.items():
            try:
                index = int(key)
            except (TypeError, ValueError):
                continue
            if isinstance(value, str):
                resolved[index] = value
        if resolved:
            return resolved
    return {index: name for index, name in enumerate(configured_names)}


def detection_metrics_from_result(
    result: Any,
    *,
    class_names: list[str] | tuple[str, ...],
    evaluation_split: str,
    confusion_matrix: Any = None,
) -> dict[str, Any]:
    """Normalize Ultralytics validation metrics without defaulting missing values."""
    box_metrics = getattr(result, "box", None)
    result_dict = getattr(result, "results_dict", {})
    if not isinstance(result_dict, dict):
        result_dict = {}
    precision = _metric_value(
        box_metrics, result_dict, "mp", "metrics/precision(B)"
    )
    recall = _metric_value(box_metrics, result_dict, "mr", "metrics/recall(B)")
    f1 = _metric_value(box_metrics, result_dict, "mf1", "metrics/F1(B)")
    if f1 is None and precision is not None and recall is not None:
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
    map50 = _metric_value(
        box_metrics, result_dict, "map50", "metrics/mAP50(B)"
    )
    map50_95 = _metric_value(
        box_metrics, result_dict, "map", "metrics/mAP50-95(B)"
    )

    names_by_id = _class_names(getattr(result, "names", None), class_names)
    class_ids = _array(
        getattr(box_metrics, "ap_class_index", None)
        if box_metrics is not None
        else None
    ).reshape(-1)
    per_class_precision = _array(
        getattr(box_metrics, "p", None) if box_metrics is not None else None
    ).reshape(-1)
    per_class_recall = _array(
        getattr(box_metrics, "r", None) if box_metrics is not None else None
    ).reshape(-1)
    per_class_f1 = _array(
        getattr(box_metrics, "f1", None) if box_metrics is not None else None
    ).reshape(-1)
    per_class_ap = _array(
        getattr(box_metrics, "ap", None) if box_metrics is not None else None
    )
    if per_class_ap.ndim == 1 and per_class_ap.size:
        per_class_ap = per_class_ap.reshape(-1, 1)

    class_positions = {
        int(raw_class_id): position
        for position, raw_class_id in enumerate(class_ids)
    }
    per_class: list[dict[str, Any]] = []
    for class_id, configured_name in enumerate(class_names):
        position = class_positions.get(class_id)
        ap_values = (
            per_class_ap[position]
            if position is not None
            and per_class_ap.ndim == 2
            and position < len(per_class_ap)
            else np.asarray([])
        )
        class_map50 = _python_scalar(ap_values[0]) if ap_values.size else None
        class_map = (
            _python_scalar(np.mean(ap_values))
            if ap_values.size
            else None
        )
        class_precision = (
            _python_scalar(per_class_precision[position])
            if position is not None and position < len(per_class_precision)
            else None
        )
        class_recall = (
            _python_scalar(per_class_recall[position])
            if position is not None and position < len(per_class_recall)
            else None
        )
        class_f1 = (
            _python_scalar(per_class_f1[position])
            if position is not None and position < len(per_class_f1)
            else None
        )
        if (
            class_f1 is None
            and class_precision is not None
            and class_recall is not None
        ):
            class_f1 = (
                2 * class_precision * class_recall
                / (class_precision + class_recall)
                if class_precision + class_recall
                else 0.0
            )
        per_class.append(
            {
                "class_id": class_id,
                "class_name": names_by_id.get(class_id, configured_name),
                "precision": class_precision,
                "recall": class_recall,
                "f1": class_f1,
                "map50": class_map50,
                "map50_95": class_map,
            }
        )

    confusion = (
        confusion_matrix
        if confusion_matrix is not None
        else getattr(result, "confusion_matrix", None)
    )
    matrix = _array(getattr(confusion, "matrix", None))
    if matrix.size:
        matrix = np.asarray(matrix)
        confusion_matrix: dict[str, Any] | None = {
            "matrix": matrix.tolist(),
            "axis_class_names": [
                names_by_id.get(index, f"class_{index}")
                for index in range(matrix.shape[0])
            ],
            "orientation": "rows=true, columns=predicted",
        }
        if matrix.ndim == 2 and matrix.shape[0] == len(class_names) + 1:
            confusion_matrix["axis_class_names"][-1] = "background"
    else:
        confusion_matrix = None

    return {
        "evaluation_split": evaluation_split,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": map50,
        "map50_95": map50_95,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix,
        "metric_status": {
            name: "computed" if value is not None else "not_available"
            for name, value in (
                ("precision", precision),
                ("recall", recall),
                ("f1", f1),
                ("map50", map50),
                ("map50_95", map50_95),
                ("confusion_matrix", confusion_matrix),
            )
        },
    }
