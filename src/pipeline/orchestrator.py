"""Build and execute resumable CLI stages for the complete research workflow."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import re
import stat as stat_module
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.utils.config import ConfigError, load_config

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PipelineError(RuntimeError):
    """Raised when a pipeline cannot be safely planned or resumed."""


@dataclass(frozen=True)
class PipelineStage:
    name: str
    command: tuple[str, ...]
    dependencies: tuple[str, ...] = ()
    outputs: tuple[Path, ...] = ()
    expensive: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "command": list(self.command),
            "dependencies": list(self.dependencies),
            "outputs": [str(path) for path in self.outputs],
            "expensive": self.expensive,
        }


def _configured_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _cli_stage(
    name: str,
    module: str,
    args: Sequence[str],
    *,
    dependencies: Sequence[str] = (),
    outputs: Sequence[Path] = (),
    expensive: bool = False,
) -> PipelineStage:
    return PipelineStage(
        name=name,
        command=(sys.executable, "-m", module, *args),
        dependencies=tuple(dependencies),
        outputs=tuple(outputs),
        expensive=expensive,
    )


def _dataset_root(config: dict[str, Any], value: str | None) -> Path:
    if value:
        root = Path(value).expanduser().resolve()
    else:
        root = _configured_path(config["data"]["root"])
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    return root


def _new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _build_run_all_stages(
    profile: str,
    config: dict[str, Any],
    dataset_root: Path,
    *,
    prepared_dir: Path,
    detection_dir: Path,
    synthetic_dir: Path,
    checkpoint_dir: Path,
    report_dir: Path,
    log_dir: Path,
    yolo_dir: Path,
    classifier_plugin: str | None,
) -> tuple[PipelineStage, ...]:
    cyclegan_dir = prepared_dir / "cyclegan"
    cyclegan_checkpoint_dir = checkpoint_dir / "cyclegan" / profile
    baseline_report = report_dir / "baseline_metrics.json"
    synthetic_report_dir = report_dir / "experiments"
    experiment_models = yolo_dir / "experiments"
    python_args = ["--profile", profile]
    return (
        _cli_stage(
            "inspect_dataset",
            "src.data.cli",
            ["inspect", "--input", str(dataset_root)],
            outputs=(),
        ),
        _cli_stage(
            "validate_dataset",
            "src.data.cli",
            [
                "report",
                "--input",
                str(dataset_root),
                "--report-dir",
                str(report_dir),
                "--manifest",
                str(_configured_path(config["paths"]["manifests"])),
            ],
            outputs=(
                report_dir / "dataset_validation.json",
                report_dir / "dataset_summary.json",
                _configured_path(config["paths"]["manifests"]),
            ),
        ),
        _cli_stage(
            "prepare_dataset",
            "scripts.prepare_dataset",
            [*python_args, "--input", str(dataset_root), "--output", str(prepared_dir)],
            outputs=(
                prepared_dir / "preprocessing_summary.json",
                cyclegan_dir / "species_manifest.csv",
            ),
        ),
        _cli_stage(
            "train_cyclegan",
            "scripts.train_cyclegan",
            [
                *python_args,
                "--data-dir",
                str(cyclegan_dir),
                "--checkpoint-dir",
                str(cyclegan_checkpoint_dir),
                "--log-dir",
                str(log_dir / "cyclegan" / profile),
            ],
            dependencies=("torch",),
            outputs=(cyclegan_checkpoint_dir / "latest.pt",),
            expensive=True,
        ),
        _cli_stage(
            "generate_synthetic",
            "scripts.generate_synthetic",
            [
                str(cyclegan_dir / "trainA"),
                "--checkpoint",
                str(cyclegan_checkpoint_dir / "latest.pt"),
                *python_args,
                "--output-dir",
                str(synthetic_dir),
                "--source-manifest",
                str(cyclegan_dir / "species_manifest.csv"),
            ],
            dependencies=("torch",),
            outputs=(synthetic_dir / "generation_manifest.csv",),
        ),
        _cli_stage(
            "validate_synthetic",
            "scripts.validate_synthetic",
            [
                *python_args,
                "--synthetic-dir",
                str(synthetic_dir),
                "--report-dir",
                str(report_dir),
            ]
            + (
                ["--classifier-plugin", classifier_plugin]
                if classifier_plugin
                else []
            ),
            outputs=(report_dir / "synthetic_quality_report.json",),
        ),
        _cli_stage(
            "prepare_yolo",
            "scripts.prepare_annotations",
            [
                *python_args,
                "--input",
                str(dataset_root),
                "--output",
                str(detection_dir),
                "--synthetic-dir",
                str(synthetic_dir),
            ],
            outputs=(detection_dir / "data.yaml", detection_dir / "manifest.csv"),
        ),
        _cli_stage(
            "train_yolo_baseline",
            "scripts.train_yolo",
            [
                *python_args,
                "--data-yaml",
                str(detection_dir / "data.yaml"),
                "--project",
                str(yolo_dir),
                "--run-name",
                "baseline",
                "--report",
                str(baseline_report),
            ],
            dependencies=("torch", "ultralytics"),
            outputs=(baseline_report,),
            expensive=True,
        ),
        _cli_stage(
            "train_yolo_synthetic",
            "scripts.run_experiments",
            [
                *python_args,
                "--input",
                str(detection_dir / "data.yaml"),
                "--output",
                str(synthetic_report_dir),
                "--model-project",
                str(experiment_models),
            ],
            dependencies=("torch", "ultralytics"),
            outputs=(synthetic_report_dir / "experiment_comparison.json",),
            expensive=True,
        ),
        _cli_stage(
            "evaluate_and_report",
            "src.pipeline.reporting",
            [
                "--report-dir",
                str(report_dir),
                "--dataset-root",
                str(dataset_root),
            ],
            outputs=(report_dir / "research_report.json",),
        ),
    )


def _plan_hash(
    profile: str,
    config: dict[str, Any],
    dataset_root: Path,
    dataset_signature: str,
    stages: Sequence[PipelineStage],
) -> str:
    payload = {
        "profile": profile,
        "config": config,
        "dataset_root": str(dataset_root),
        "dataset_signature": dataset_signature,
        "stages": [stage.to_dict() for stage in stages],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _dataset_signature(root: Path) -> str:
    xor_digest = bytearray(32)
    sum_digest = 0
    entry_count = 0
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                details = entry.stat(follow_symlinks=False)
                if stat_module.S_ISDIR(details.st_mode):
                    entry_type = "D"
                    pending.append(Path(entry.path))
                elif stat_module.S_ISREG(details.st_mode):
                    entry_type = "F"
                else:
                    entry_type = "L"
                relative = Path(entry.path).relative_to(root).as_posix()
                record = (
                    f"{entry_type}\0{relative}\0{details.st_size}\0"
                    f"{details.st_mtime_ns}\0{details.st_mode}"
                ).encode("utf-8")
                leaf = hashlib.sha256(record).digest()
                for index, value in enumerate(leaf):
                    xor_digest[index] ^= value
                sum_digest = (
                    sum_digest + int.from_bytes(leaf, "big")
                ) % (1 << 256)
                entry_count += 1
    root_stat = root.stat()
    payload = (
        f"root\0{root_stat.st_mtime_ns}\0{root_stat.st_mode}\0{entry_count}\0".encode(
            "utf-8"
        )
        + bytes(xor_digest)
        + sum_digest.to_bytes(32, "big")
    )
    return hashlib.sha256(payload).hexdigest()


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


def validate_dependencies(stages: Sequence[PipelineStage]) -> dict[str, list[str]]:
    required = sorted({item for stage in stages for item in stage.dependencies})
    missing: list[str] = []
    for package in required:
        try:
            available = importlib.util.find_spec(package) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            available = False
        if not available:
            missing.append(package)
    if missing:
        install_hints = {
            "torch": "Install PyTorch for this host and CUDA environment.",
            "ultralytics": 'Install the optional detector with `pip install -e ".[yolo]"`.',
        }
        details = "; ".join(
            f"{package}: {install_hints.get(package, 'install the required package')}"
            for package in missing
        )
        raise PipelineError(f"Missing pipeline dependency(s): {details}")
    return {"required": required, "missing": missing}


def _run_command(
    command: Sequence[str],
    *,
    log_path: Path | None = None,
    profile: str | None = None,
) -> int:
    env = os.environ.copy()
    if profile:
        env["WILDLIFE_PROFILE"] = profile
    log_file = None
    try:
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("a", encoding="utf-8")
        process = subprocess.Popen(
            list(command),
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            if log_file:
                log_file.write(line)
                log_file.flush()
        return process.wait()
    except KeyboardInterrupt:
        process.terminate()
        process.wait()
        raise
    finally:
        if log_file:
            log_file.close()


def run_single_stage(
    stage: PipelineStage,
    *,
    profile: str,
    dry_run: bool = False,
    yes: bool = False,
) -> int:
    if dry_run:
        print(json.dumps(stage.to_dict(), indent=2, ensure_ascii=False))
        return 0
    validate_dependencies((stage,))
    if stage.expensive and not yes:
        try:
            confirmation = input(
                f"Stage '{stage.name}' may use substantial compute. Continue? [y/N] "
            )
        except EOFError:
            confirmation = ""
        if confirmation.strip().lower() not in {"y", "yes"}:
            logger.info("Stage cancelled before training.")
            return 1
    return _run_command(stage.command, profile=profile)


def run_pipeline(
    *,
    profile: str,
    dataset_root: str | None = None,
    prepared_dir: str | None = None,
    detection_dir: str | None = None,
    synthetic_dir: str | None = None,
    checkpoint_dir: str | None = None,
    report_dir: str | None = None,
    log_dir: str | None = None,
    yolo_dir: str | None = None,
    state_file: str | None = None,
    classifier_plugin: str | None = None,
    dry_run: bool = False,
    resume: bool = True,
    yes: bool = False,
) -> int:
    config = load_config(profile)
    root = _dataset_root(config, dataset_root)
    configured_processed = _configured_path(config["paths"]["processed"])
    configured_reports = _configured_path(config["paths"]["reports"])
    configured_checkpoints = _configured_path(config["paths"]["checkpoints"])
    configured_logs = _configured_path(config["paths"]["logs"])
    configured_yolo = _configured_path(config["paths"]["yolo"])
    state_path = (
        Path(state_file).expanduser().resolve()
        if state_file
        else configured_reports / f"pipeline_state_{profile}.json"
    )
    prior_state: dict[str, Any] | None = None
    run_id: str | None = None
    if resume and state_path.is_file():
        try:
            prior_state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise PipelineError(f"Cannot read pipeline state {state_path}: {error}") from error
        if not isinstance(prior_state, dict):
            raise PipelineError(f"Invalid pipeline state format: {state_path}")
        if not isinstance(prior_state.get("stages"), dict):
            raise PipelineError(f"Invalid pipeline stage map in {state_path}")
        run_id = prior_state.get("run_id")
        if run_id is not None and (
            not isinstance(run_id, str)
            or re.fullmatch(r"\d{8}T\d{12}Z", run_id) is None
        ):
            raise PipelineError(f"Invalid run_id in pipeline state: {state_path}")
    elif not resume:
        run_id = _new_run_id()
    else:
        protected_outputs = [
            configured_processed / "detection",
            configured_yolo / "baseline",
            configured_reports / "experiments" / "experiment_state.json",
        ]
        if any(path.exists() for path in protected_outputs):
            run_id = _new_run_id()
    run_suffix = f"run-{run_id}" if run_id else ""

    def selected_path(value: str | None, default: Path, *, unique: bool = False) -> Path:
        path = Path(value).expanduser().resolve() if value else default
        return path / run_suffix if unique and run_suffix else path

    prepared = selected_path(
        prepared_dir,
        configured_processed / root.name,
        unique=True,
    )
    detection = selected_path(
        detection_dir,
        configured_processed / "detection",
        unique=True,
    )
    synthetic = selected_path(
        synthetic_dir,
        _configured_path(config["paths"]["synthetic"]),
        unique=True,
    )
    checkpoints = selected_path(
        checkpoint_dir, configured_checkpoints, unique=True
    )
    reports = selected_path(report_dir, configured_reports, unique=True)
    logs = selected_path(log_dir, configured_logs, unique=True)
    yolo = selected_path(yolo_dir, configured_yolo, unique=True)
    for label, output_path in (
        ("prepared dataset", prepared),
        ("detection dataset", detection),
        ("synthetic output", synthetic),
        ("checkpoints", checkpoints),
        ("reports", reports),
        ("logs", logs),
        ("YOLO models", yolo),
    ):
        try:
            output_path.relative_to(root)
        except ValueError:
            continue
        raise PipelineError(
            f"The {label} output must be outside the read-only dataset: {output_path}"
        )
    manifest_path = _configured_path(config["paths"]["manifests"])
    try:
        manifest_path.relative_to(root)
    except ValueError:
        pass
    else:
        raise PipelineError(
            "The canonical manifest output must be outside the read-only dataset: "
            f"{manifest_path}"
        )
    stages = _build_run_all_stages(
        profile,
        config,
        root,
        prepared_dir=prepared,
        detection_dir=detection,
        synthetic_dir=synthetic,
        checkpoint_dir=checkpoints,
        report_dir=reports,
        log_dir=logs,
        yolo_dir=yolo,
        classifier_plugin=classifier_plugin,
    )
    if dry_run:
        dependency_status: dict[str, Any]
        try:
            dependency_status = validate_dependencies(stages)
        except PipelineError as error:
            dependency_status = {
                "required": sorted(
                    {item for stage in stages for item in stage.dependencies}
                ),
                "available": False,
                "error": str(error),
            }
        print(
            json.dumps(
                {
                    "profile": profile,
                    "dataset_root": str(root),
                    "state_file": str(state_path),
                    "resume": resume,
                    "dependencies": dependency_status,
                    "stages": [stage.to_dict() for stage in stages],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    annotation_status = (
        prior_state.get("stages", {}).get("prepare_yolo", {})
        if prior_state
        else {}
    )
    annotation_outputs_complete = all(
        path.is_file() for path in (detection / "data.yaml", detection / "manifest.csv")
    )
    if (
        detection.is_dir()
        and any(detection.iterdir())
        and not (
            resume
            and annotation_status.get("status") == "completed"
            and annotation_outputs_complete
        )
    ):
        raise PipelineError(
            "The annotation-preparation output already contains data and cannot be "
            "safely overwritten. Choose a new --detection-dir or use --no-resume."
        )

    validate_dependencies(stages)
    if any(stage.expensive for stage in stages) and not yes:
        try:
            confirmation = input(
                "run-all includes CycleGAN and YOLO training and may use substantial "
                "compute. Continue? [y/N] "
            )
        except EOFError:
            confirmation = ""
        if confirmation.strip().lower() not in {"y", "yes"}:
            logger.info("Pipeline cancelled before training.")
            return 1

    logger.info("Fingerprinting dataset file paths and metadata for resume safety.")
    dataset_signature = _dataset_signature(root)
    current_plan_hash = _plan_hash(
        profile,
        config,
        root,
        dataset_signature,
        stages,
    )
    if resume and prior_state is not None:
        state = prior_state
        if state.get("plan_hash") != current_plan_hash:
            raise PipelineError(
                "Pipeline configuration, dataset signature, or paths changed since "
                "this state was created. "
                "Use --no-resume for a new run or provide a different --state-file."
            )
        state.setdefault("stages", {})
    else:
        state = {
            "schema_version": 1,
            "plan_hash": current_plan_hash,
            "profile": profile,
            "dataset_root": str(root),
            "dataset_signature": dataset_signature,
            "run_id": run_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "stages": {},
        }
        _atomic_json(state_path, state)

    for stage in stages:
        entry = state["stages"].get(stage.name, {})
        if (
            resume
            and entry.get("status") == "completed"
            and all(path.exists() for path in stage.outputs)
        ):
            logger.info("Skipping completed stage %s.", stage.name)
            continue
        log_path = logs / "pipeline" / f"{stage.name}.log"
        entry.update(
            {
                "status": "running",
                "command": list(stage.command),
                "started_at": datetime.now(timezone.utc).isoformat(),
                "outputs": [str(path) for path in stage.outputs],
                "log_file": str(log_path),
            }
        )
        state["stages"][stage.name] = entry
        _atomic_json(state_path, state)
        logger.info("Starting pipeline stage %s.", stage.name)
        try:
            return_code = _run_command(
                stage.command,
                log_path=log_path,
                profile=profile,
            )
        except KeyboardInterrupt:
            entry["status"] = "interrupted"
            entry["error"] = "Interrupted by user."
            entry["finished_at"] = datetime.now(timezone.utc).isoformat()
            _atomic_json(state_path, state)
            return 130
        except OSError as error:
            entry["status"] = "failed"
            entry["error"] = str(error)
            entry["finished_at"] = datetime.now(timezone.utc).isoformat()
            _atomic_json(state_path, state)
            logger.error("Could not start pipeline stage %s: %s", stage.name, error)
            return 2
        if return_code != 0:
            entry["status"] = "failed"
            entry["return_code"] = return_code
            entry["finished_at"] = datetime.now(timezone.utc).isoformat()
            _atomic_json(state_path, state)
            logger.error(
                "Pipeline stopped at %s (exit code %d). See %s.",
                stage.name,
                return_code,
                log_path,
            )
            return return_code
        missing_outputs = [str(path) for path in stage.outputs if not path.exists()]
        if missing_outputs:
            entry["status"] = "failed"
            entry["error"] = f"Expected output(s) missing: {missing_outputs}"
            entry["finished_at"] = datetime.now(timezone.utc).isoformat()
            _atomic_json(state_path, state)
            logger.error("%s", entry["error"])
            return 1
        entry["status"] = "completed"
        entry["finished_at"] = datetime.now(timezone.utc).isoformat()
        entry.pop("error", None)
        _atomic_json(state_path, state)

    state["status"] = "completed"
    state["finished_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(state_path, state)
    logger.info("Pipeline completed. Status: %s", state_path)
    return 0


def read_pipeline_status(state_file: str | Path) -> dict[str, Any]:
    path = Path(state_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Pipeline status file does not exist: {path}")
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PipelineError(f"Cannot read pipeline status {path}: {error}") from error
    if not isinstance(status, dict) or not isinstance(status.get("stages"), dict):
        raise PipelineError(f"Invalid pipeline status format: {path}")
    return status
