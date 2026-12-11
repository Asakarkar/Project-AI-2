import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from src.cli import main
from src.pipeline import orchestrator
from src.pipeline.orchestrator import PipelineError, PipelineStage


def _make_images(root: Path, count: int = 6) -> None:
    root.mkdir(parents=True)
    for index in range(count):
        image = Image.new("RGB", (32, 32), (index * 20, 40, 80))
        ImageDraw.Draw(image).rectangle(
            (index, index, 10 + index, 10 + index),
            fill=(220, 100 + index, 30),
        )
        image.save(root / f"sample-{index}.png")


def test_temporary_dataset_inspect_validate_and_prepare(tmp_path, monkeypatch):
    source = tmp_path / "wildlife"
    _make_images(source)
    monkeypatch.setenv("WILDLIFE_MANIFEST_PATH", str(tmp_path / "manifests" / "sample.csv"))

    assert main(["inspect", "--profile", "local", "--input", str(source)]) == 0
    assert (
        main(
            [
                "validate",
                "--profile",
                "local",
                "--kind",
                "dataset",
                "--input",
                str(source),
                "--report-dir",
                str(tmp_path / "reports"),
            ]
        )
        == 0
    )
    prepared = tmp_path / "prepared"
    assert (
        main(
            [
                "prepare",
                "--profile",
                "local",
                "--input",
                str(source),
                "--output",
                str(prepared),
                "--images-only",
            ]
        )
        == 0
    )

    assert (tmp_path / "reports" / "dataset_validation.json").is_file()
    assert (prepared / "preprocessed_manifest.csv").is_file()
    assert (prepared / "preprocessing_summary.json").is_file()
    assert len(list((prepared / "images").rglob("*.png"))) == 6


def test_run_all_dry_run_lists_pipeline_without_writing_state(tmp_path, capsys):
    source = tmp_path / "wildlife"
    _make_images(source)
    state_file = tmp_path / "pipeline-state.json"
    report_dir = tmp_path / "reports"

    assert (
        main(
            [
                "run-all",
                "--profile",
                "local",
                "--input",
                str(source),
                "--report-dir",
                str(report_dir),
                "--state-file",
                str(state_file),
                "--dry-run",
            ]
        )
        == 0
    )

    plan = json.loads(capsys.readouterr().out)
    assert [stage["name"] for stage in plan["stages"]] == [
        "inspect_dataset",
        "validate_dataset",
        "prepare_dataset",
        "train_cyclegan",
        "generate_synthetic",
        "validate_synthetic",
        "prepare_yolo",
        "train_yolo_baseline",
        "train_yolo_synthetic",
        "evaluate_and_report",
    ]
    assert all(
        str(source) in " ".join(stage["command"])
        for stage in plan["stages"][:3]
    )
    assert not state_file.exists()


def test_run_all_resume_skips_a_completed_stage(tmp_path, monkeypatch):
    source = tmp_path / "wildlife"
    _make_images(source, count=1)
    state_file = tmp_path / "pipeline-state.json"

    def single_stage(
        profile,
        config,
        dataset_root,
        *,
        prepared_dir,
        detection_dir,
        synthetic_dir,
        checkpoint_dir,
        report_dir,
        log_dir,
        yolo_dir,
        classifier_plugin,
    ):
        output = report_dir / "stage-output.txt"
        command = (
            sys.executable,
            "-c",
            (
                "from pathlib import Path; "
                f"p=Path({str(output)!r}); "
                "p.parent.mkdir(parents=True, exist_ok=True); "
                "p.write_text('executed', encoding='utf-8')"
            ),
        )
        return (
            PipelineStage(
                name="test_stage",
                command=command,
                outputs=(output,),
            ),
        )

    monkeypatch.setattr(orchestrator, "_build_run_all_stages", single_stage)
    options = {
        "profile": "local",
        "dataset_root": str(source),
        "report_dir": str(tmp_path / "reports"),
        "state_file": str(state_file),
        "yes": True,
        "resume": False,
    }

    assert orchestrator.run_pipeline(**options) == 0
    state = orchestrator.read_pipeline_status(state_file)
    run_id = state["run_id"]
    output = tmp_path / "reports" / f"run-{run_id}" / "stage-output.txt"
    assert output.read_text(encoding="utf-8") == "executed"
    options["resume"] = True
    assert orchestrator.run_pipeline(**options) == 0
    state = orchestrator.read_pipeline_status(state_file)
    assert state["stages"]["test_stage"]["status"] == "completed"
    assert output.read_text(encoding="utf-8") == "executed"
    assert Path(state["stages"]["test_stage"]["log_file"]).is_file()
    source_image = source / "sample-0.png"
    source_image.write_bytes(source_image.read_bytes() + b"changed")
    with pytest.raises(PipelineError, match="dataset signature"):
        orchestrator.run_pipeline(**options)


def test_expensive_stage_requires_confirmation(tmp_path, monkeypatch):
    def unexpected_execution(*args, **kwargs):
        raise AssertionError("Training must not start without confirmation.")

    monkeypatch.setattr("builtins.input", lambda _prompt: "no")
    monkeypatch.setattr(orchestrator, "_run_command", unexpected_execution)
    stage = PipelineStage(
        name="training",
        command=(sys.executable, "-c", "raise SystemExit(0)"),
        expensive=True,
    )

    assert orchestrator.run_single_stage(stage, profile="local") == 1
