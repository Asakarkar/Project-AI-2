"""Combine completed pipeline artifacts without deriving or fabricating metrics."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _read_optional(path: Path) -> Any:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def generate_research_report(
    report_dir: str | Path,
    *,
    dataset_root: str | Path,
) -> Path:
    reports = Path(report_dir).expanduser().resolve()
    experiment_path = reports / "experiments" / "experiment_comparison.json"
    experiment = _read_optional(experiment_path)
    if not isinstance(experiment, dict) or not isinstance(
        experiment.get("results"), list
    ):
        raise FileNotFoundError(
            "Completed experiment comparison is missing or invalid: "
            f"{experiment_path}. Run synthetic-enhanced experiments first."
        )
    if not experiment["results"]:
        raise ValueError(f"No completed experiment results are present in {experiment_path}.")

    report = {
        "report_type": "wildlife_detection_research_pipeline",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(Path(dataset_root).expanduser().resolve()),
        "artifacts": {
            "dataset_summary": _read_optional(reports / "dataset_summary.json"),
            "dataset_validation": _read_optional(
                reports / "dataset_validation.json"
            ),
            "synthetic_quality": _read_optional(
                reports / "synthetic_quality_report.json"
            ),
            "baseline_metrics": _read_optional(reports / "baseline_metrics.json"),
            "experiment_comparison": experiment,
        },
        "interpretation_policy": (
            "This report combines recorded outputs only. It does not infer missing "
            "metrics or treat software smoke tests as scientific evidence."
        ),
    }
    destination = reports / "research_report.json"
    reports.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".research_report.",
        suffix=".tmp",
        dir=reports,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False, sort_keys=True)
            file.write("\n")
        os.replace(temporary_name, destination)
    finally:
        Path(temporary_name).unlink(missing_ok=True)
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", required=True)
    parser.add_argument("--dataset-root", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = generate_research_report(
        args.report_dir,
        dataset_root=args.dataset_root,
    )
    print(json.dumps({"research_report": str(report)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
