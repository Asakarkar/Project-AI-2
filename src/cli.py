"""Project command-line interface for diagnostics and research pipeline stages."""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
from pathlib import Path
from typing import Any

from src.data.dataset_splitter import DEFAULT_GROUP_FIELDS
from src.pipeline.orchestrator import (
    PipelineError,
    PipelineStage,
    _cli_stage,
    _configured_path,
    _dataset_root,
    read_pipeline_status,
    run_pipeline,
    run_single_stage,
)
from src.utils.config import ConfigError, load_config

logger = logging.getLogger("project_ai_2")


def _system_info() -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "pytorch_available": False,
        "pytorch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_count": 0,
        "gpus": [],
    }

    try:
        import torch
    except ImportError:
        result["pytorch_error"] = "PyTorch is not installed."
        return result

    result["pytorch_available"] = True
    result["pytorch_version"] = torch.__version__
    result["cuda_available"] = torch.cuda.is_available()
    result["cuda_version"] = torch.version.cuda
    result["gpu_count"] = torch.cuda.device_count()
    result["gpus"] = [
        torch.cuda.get_device_name(index)
        for index in range(torch.cuda.device_count())
    ]
    return result


def _add_profile(parser: argparse.ArgumentParser, *, required: bool = False) -> None:
    parser.add_argument(
        "--profile",
        choices=("local", "dgx"),
        required=required,
        default=None if required else os.environ.get("WILDLIFE_PROFILE", "local"),
        help="Configuration profile (local or dgx).",
    )


def _add_dry_run(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without running them.",
    )


def _add_training_confirmation(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm expensive training without an interactive prompt.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description=(
            "Inspect, prepare, train, generate, validate, and evaluate the "
            "Project_AI_2 wildlife research workflow."
        ),
    )
    commands = parser.add_subparsers(dest="command")

    config_parser = commands.add_parser(
        "config", help="Load and validate an environment profile."
    )
    config_parser.add_argument("--profile", choices=("local", "dgx"), required=True)

    commands.add_parser(
        "system-info", help="Report Python, PyTorch, CUDA and GPU availability."
    )

    inspect_parser = commands.add_parser("inspect", help="Inspect dataset structure.")
    _add_profile(inspect_parser)
    inspect_source = inspect_parser.add_mutually_exclusive_group()
    inspect_source.add_argument("--input", help="Dataset directory.")
    inspect_source.add_argument("--zip", help="Manually supplied ZIP archive.")
    inspect_parser.add_argument("--format", help="Explicit dataset format override.")
    _add_dry_run(inspect_parser)

    prepare_parser = commands.add_parser(
        "prepare", help="Preprocess images and create reproducible splits."
    )
    _add_profile(prepare_parser)
    prepare_parser.add_argument("--input", help="Dataset directory.")
    prepare_parser.add_argument("--output", help="Prepared dataset output directory.")
    prepare_parser.add_argument("--resolution", type=int)
    prepare_parser.add_argument("--workers", type=int)
    prepare_parser.add_argument("--images-only", action="store_true")
    _add_dry_run(prepare_parser)

    cycle_parser = commands.add_parser(
        "train-cyclegan", help="Train/resume the day-to-night CycleGAN."
    )
    _add_profile(cycle_parser)
    cycle_parser.add_argument("--data-dir", help="Prepared CycleGAN dataset directory.")
    cycle_parser.add_argument("--checkpoint-dir", help="CycleGAN checkpoint directory.")
    cycle_parser.add_argument("--log-dir", help="TensorBoard log directory.")
    cycle_parser.add_argument("--epochs", type=int)
    _add_dry_run(cycle_parser)
    _add_training_confirmation(cycle_parser)

    generate_parser = commands.add_parser(
        "generate", help="Generate CycleGAN translations or pixel-only simulations."
    )
    _add_profile(generate_parser)
    generate_parser.add_argument(
        "--mode",
        choices=("cyclegan", "simulation"),
        default="cyclegan",
        help="Generation method; simulation does not require a checkpoint.",
    )
    generate_parser.add_argument("--input", help="Image or image directory.")
    generate_parser.add_argument("--checkpoint", help="Trained CycleGAN checkpoint.")
    generate_parser.add_argument("--source-manifest", help="Prepared CycleGAN manifest.")
    generate_parser.add_argument("--output-dir", help="Synthetic output directory.")
    generate_parser.add_argument("--dataset-root", help="Prepared detection dataset root.")
    generate_parser.add_argument("--dataset-manifest", help="Prepared detection manifest CSV.")
    generate_parser.add_argument("--raw-root", help="Original source image root.")
    generate_parser.add_argument("--coco-json", help="Original COCO metadata JSON.")
    generate_parser.add_argument(
        "--approval-manifest",
        help="CSV containing manually approved daytime training images.",
    )
    generate_parser.add_argument("--source-limit", type=int)
    generate_parser.add_argument(
        "--intensity",
        type=float,
        action="append",
        help="Simulation intensity in [0, 1]; repeat to generate variants.",
    )
    generate_parser.add_argument("--gamma-intensity", type=float)
    generate_parser.add_argument("--noise-intensity", type=float)
    generate_parser.add_argument("--spatial-intensity", type=float)
    generate_parser.add_argument("--vignette-intensity", type=float)
    generate_parser.add_argument(
        "--sim-preset",
        choices=("baseline", "gamma_only", "noise_only", "spatial_only", "combined"),
    )
    generate_parser.add_argument("--seed", type=int)
    _add_dry_run(generate_parser)

    validate_parser = commands.add_parser(
        "validate", help="Validate dataset files and/or synthetic image quality."
    )
    _add_profile(validate_parser)
    validate_parser.add_argument(
        "--kind",
        choices=("dataset", "synthetic", "both"),
        default="dataset",
        help="Validation target; run-all invokes both at their appropriate stages.",
    )
    validate_parser.add_argument("--input", help="Dataset directory.")
    validate_parser.add_argument("--synthetic-dir", help="Generated image directory.")
    validate_parser.add_argument("--report-dir", help="Report output directory.")
    validate_parser.add_argument(
        "--classifier-plugin",
        help="Trusted species classifier plugin as module:factory.",
    )
    validate_parser.add_argument("--format", help="Explicit dataset format override.")
    _add_dry_run(validate_parser)

    annotation_parser = commands.add_parser(
        "prepare-yolo", help="Prepare real and eligible synthetic YOLO annotations."
    )
    _add_profile(annotation_parser)
    annotation_parser.add_argument("--input", help="Annotated real dataset directory.")
    annotation_parser.add_argument("--output", help="Prepared detection dataset root.")
    annotation_parser.add_argument("--synthetic-dir", help="Generated image directory.")
    annotation_parser.add_argument("--seed", type=int)
    annotation_parser.add_argument("--train-fraction", type=float)
    annotation_parser.add_argument("--validation-fraction", type=float)
    annotation_parser.add_argument("--test-fraction", type=float)
    annotation_parser.add_argument(
        "--group-fields",
        nargs="+",
        choices=DEFAULT_GROUP_FIELDS,
        help="Split grouping fields; identical image checksums are always grouped.",
    )
    annotation_parser.add_argument("--preview-limit", type=int)
    _add_dry_run(annotation_parser)

    yolo_parser = commands.add_parser(
        "train-yolo", help="Train a real-only baseline or run synthetic comparisons."
    )
    _add_profile(yolo_parser)
    yolo_parser.add_argument(
        "--mode",
        choices=("baseline", "synthetic"),
        required=True,
        help="Baseline trains real-only; synthetic runs configured real/synthetic trials.",
    )
    yolo_parser.add_argument("--input", help="Prepared detection data.yaml.")
    yolo_parser.add_argument("--project", help="YOLO checkpoint output directory.")
    yolo_parser.add_argument("--report-dir", help="Report output directory.")
    yolo_parser.add_argument("--epochs", type=int)
    yolo_parser.add_argument("--device", help="CPU, CUDA, or device selector.")
    resume = yolo_parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", dest="resume", action="store_true")
    resume.add_argument("--no-resume", dest="resume", action="store_false")
    yolo_parser.set_defaults(resume=None)
    _add_dry_run(yolo_parser)
    _add_training_confirmation(yolo_parser)

    evaluate_parser = commands.add_parser(
        "evaluate", help="Publish a report from completed evaluation artifacts."
    )
    _add_profile(evaluate_parser)
    evaluate_parser.add_argument("--input", help="Dataset root for report metadata.")
    evaluate_parser.add_argument("--report-dir", help="Report root.")
    _add_dry_run(evaluate_parser)

    run_parser = commands.add_parser(
        "run-all", help="Run/resume the complete end-to-end research pipeline."
    )
    _add_profile(run_parser)
    run_parser.add_argument("--input", help="Dataset directory.")
    run_parser.add_argument("--prepared-dir")
    run_parser.add_argument("--detection-dir")
    run_parser.add_argument("--synthetic-dir")
    run_parser.add_argument("--checkpoint-dir")
    run_parser.add_argument("--report-dir")
    run_parser.add_argument("--log-dir")
    run_parser.add_argument("--yolo-dir")
    run_parser.add_argument("--state-file")
    run_parser.add_argument(
        "--classifier-plugin",
        help="Trusted species classifier plugin as module:factory.",
    )
    resume_pipeline = run_parser.add_mutually_exclusive_group()
    resume_pipeline.add_argument("--resume", dest="resume", action="store_true")
    resume_pipeline.add_argument("--no-resume", dest="resume", action="store_false")
    run_parser.set_defaults(resume=True)
    _add_dry_run(run_parser)
    _add_training_confirmation(run_parser)

    status_parser = commands.add_parser(
        "status", help="Show the saved run-all pipeline status."
    )
    _add_profile(status_parser)
    status_parser.add_argument("--state-file", help="Pipeline state JSON path.")

    return parser


def _profile(args: argparse.Namespace) -> str:
    return args.profile or "local"


def _input_path(config: dict[str, Any], value: str | None) -> Path:
    return _dataset_root(config, value)


def _direct_stages(args: argparse.Namespace) -> tuple[str, tuple[PipelineStage, ...]]:
    profile = _profile(args)
    config = load_config(profile)
    configured_dataset_root = (
        Path(args.input).expanduser().resolve()
        if getattr(args, "input", None)
        else _configured_path(config["data"]["root"])
    )
    processed_root = _configured_path(config["paths"]["processed"])
    report_dir = (
        Path(args.report_dir).expanduser().resolve()
        if getattr(args, "report_dir", None)
        else _configured_path(config["paths"]["reports"])
    )
    python_profile = ["--profile", profile]

    if args.command == "inspect":
        if args.zip:
            archive = Path(args.zip).expanduser().resolve()
            return profile, (
                _cli_stage(
                    "inspect_dataset",
                    "src.data.cli",
                    ["inspect", "--zip", str(archive)]
                    + (["--format", args.format] if args.format else []),
                ),
            )
        dataset_root = _input_path(config, str(configured_dataset_root))
        command = ["inspect", "--input", str(dataset_root)]
        if args.format:
            command.extend(["--format", args.format])
        return profile, (_cli_stage("inspect_dataset", "src.data.cli", command),)

    if args.command == "prepare":
        dataset_root = _input_path(config, str(configured_dataset_root))
        output = (
            Path(args.output).expanduser().resolve()
            if args.output
            else processed_root / dataset_root.name
        )
        command = [
            *python_profile,
            "--input",
            str(dataset_root),
            "--output",
            str(output),
        ]
        if args.resolution is not None:
            command.extend(["--resolution", str(args.resolution)])
        if args.workers is not None:
            command.extend(["--workers", str(args.workers)])
        if args.images_only:
            command.append("--images-only")
        return profile, (
            _cli_stage("prepare_dataset", "scripts.prepare_dataset", command),
        )

    if args.command == "train-cyclegan":
        data_dir = (
            Path(args.data_dir).expanduser().resolve()
            if args.data_dir
            else processed_root / configured_dataset_root.name / "cyclegan"
        )
        checkpoint_dir = (
            Path(args.checkpoint_dir).expanduser().resolve()
            if args.checkpoint_dir
            else _configured_path(config["paths"]["checkpoints"])
            / "cyclegan"
            / profile
        )
        log_dir = (
            Path(args.log_dir).expanduser().resolve()
            if args.log_dir
            else _configured_path(config["paths"]["logs"]) / "cyclegan" / profile
        )
        command = [
            *python_profile,
            "--data-dir",
            str(data_dir),
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--log-dir",
            str(log_dir),
        ]
        if args.epochs is not None:
            command.extend(["--epochs", str(args.epochs)])
        return profile, (
            _cli_stage(
                "train_cyclegan",
                "scripts.train_cyclegan",
                command,
                dependencies=("torch",),
                expensive=True,
            ),
        )

    if args.command == "generate":
        if args.mode == "simulation":
            if (
                not args.dataset_root
                or not args.raw_root
                or not args.approval_manifest
                or args.source_limit is None
            ):
                raise PipelineError(
                    "Simulation mode requires --dataset-root, --raw-root, "
                    "--approval-manifest, and --source-limit."
                )
            output_dir = (
                Path(args.output_dir).expanduser().resolve()
                if args.output_dir
                else _configured_path(config["paths"]["synthetic"])
                / "ena24_lowlight_sim_v1"
            )
            command = [
                "--mode",
                "simulation",
                *python_profile,
                "--dataset-root",
                str(Path(args.dataset_root).expanduser().resolve()),
                "--raw-root",
                str(Path(args.raw_root).expanduser().resolve()),
                "--approval-manifest",
                str(Path(args.approval_manifest).expanduser().resolve()),
                "--source-limit",
                str(args.source_limit),
                "--output-dir",
                str(output_dir),
            ]
            for argument, option in (
                ("dataset_manifest", "--dataset-manifest"),
                ("coco_json", "--coco-json"),
            ):
                value = getattr(args, argument)
                if value:
                    command.extend(
                        [option, str(Path(value).expanduser().resolve())]
                    )
            if args.seed is not None:
                command.extend(["--seed", str(args.seed)])
            for intensity in args.intensity or []:
                command.extend(["--intensity", str(intensity)])
            for attr, opt in (
                ("gamma_intensity", "--gamma-intensity"),
                ("noise_intensity", "--noise-intensity"),
                ("spatial_intensity", "--spatial-intensity"),
                ("vignette_intensity", "--vignette-intensity"),
                ("sim_preset", "--sim-preset"),
            ):
                val = getattr(args, attr, None)
                if val is not None:
                    command.extend([opt, str(val)])
            return profile, (
                _cli_stage(
                    "generate_synthetic",
                    "scripts.generate_synthetic",
                    command,
                ),
            )

        default_cycle_dir = (
            Path(args.source_manifest).expanduser().resolve().parent
            if args.source_manifest
            else processed_root / configured_dataset_root.name / "cyclegan"
        )
        input_path = (
            Path(args.input).expanduser().resolve()
            if args.input
            else default_cycle_dir / "trainA"
        )
        checkpoint = (
            Path(args.checkpoint).expanduser().resolve()
            if args.checkpoint
            else _configured_path(config["paths"]["checkpoints"])
            / "cyclegan"
            / profile
            / "latest.pt"
        )
        source_manifest = (
            Path(args.source_manifest).expanduser().resolve()
            if args.source_manifest
            else default_cycle_dir / "species_manifest.csv"
        )
        output_dir = (
            Path(args.output_dir).expanduser().resolve()
            if args.output_dir
            else _configured_path(config["paths"]["synthetic"])
        )
        command = [
            str(input_path),
            "--mode",
            "cyclegan",
            "--checkpoint",
            str(checkpoint),
            *python_profile,
            "--output-dir",
            str(output_dir),
            "--source-manifest",
            str(source_manifest),
        ]
        if args.seed is not None:
            command.extend(["--seed", str(args.seed)])
        return profile, (
            _cli_stage(
                "generate_synthetic",
                "scripts.generate_synthetic",
                command,
                dependencies=("torch",),
            ),
        )

    if args.command == "validate":
        stages: list[PipelineStage] = []
        if args.kind in {"dataset", "both"}:
            dataset_root = _input_path(config, str(configured_dataset_root))
            dataset_command = [
                "report",
                "--input",
                str(dataset_root),
                "--report-dir",
                str(report_dir),
                "--manifest",
                str(_configured_path(config["paths"]["manifests"])),
            ]
            if args.format:
                dataset_command.extend(["--format", args.format])
            stages.append(
                _cli_stage("validate_dataset", "src.data.cli", dataset_command)
            )
        if args.kind in {"synthetic", "both"}:
            synthetic_dir = (
                Path(args.synthetic_dir).expanduser().resolve()
                if args.synthetic_dir
                else _configured_path(config["paths"]["synthetic"])
            )
            synthetic_command = [
                *python_profile,
                "--synthetic-dir",
                str(synthetic_dir),
                "--report-dir",
                str(report_dir),
            ]
            if args.classifier_plugin:
                synthetic_command.extend(
                    ["--classifier-plugin", args.classifier_plugin]
                )
            stages.append(
                _cli_stage(
                    "validate_synthetic",
                    "scripts.validate_synthetic",
                    synthetic_command,
                )
            )
        return profile, tuple(stages)

    if args.command == "prepare-yolo":
        dataset_root = _input_path(config, str(configured_dataset_root))
        output = (
            Path(args.output).expanduser().resolve()
            if args.output
            else processed_root / "detection"
        )
        command = [*python_profile, "--input", str(dataset_root), "--output", str(output)]
        if args.synthetic_dir:
            command.extend(
                ["--synthetic-dir", str(Path(args.synthetic_dir).expanduser().resolve())]
            )
        for argument, option in (
            ("seed", "--seed"),
            ("train_fraction", "--train-fraction"),
            ("validation_fraction", "--validation-fraction"),
            ("test_fraction", "--test-fraction"),
            ("preview_limit", "--preview-limit"),
        ):
            value = getattr(args, argument)
            if value is not None:
                command.extend([option, str(value)])
        if args.group_fields:
            command.extend(["--group-fields", *args.group_fields])
        return profile, (
            _cli_stage("prepare_yolo", "scripts.prepare_annotations", command),
        )

    if args.command == "train-yolo":
        detection_yaml = (
            Path(args.input).expanduser().resolve()
            if args.input
            else processed_root / "detection" / "data.yaml"
        )
        yolo_dir = (
            Path(args.project).expanduser().resolve()
            if args.project
            else _configured_path(config["paths"]["yolo"])
        )
        report_root = report_dir
        if args.mode == "baseline":
            command = [
                *python_profile,
                "--data-yaml",
                str(detection_yaml),
                "--project",
                str(yolo_dir),
                "--report",
                str(report_root / "baseline_metrics.json"),
            ]
            if args.epochs is not None:
                command.extend(["--epochs", str(args.epochs)])
            if args.device:
                command.extend(["--device", args.device])
            if args.resume is not None:
                command.append("--resume" if args.resume else "--no-resume")
            return profile, (
                _cli_stage(
                    "train_yolo_baseline",
                    "scripts.train_yolo",
                    command,
                    dependencies=("torch", "ultralytics"),
                    expensive=True,
                ),
            )
        experiment_output = report_root / "experiments"
        experiment_models = yolo_dir / "experiments"
        command = [
            *python_profile,
            "--input",
            str(detection_yaml),
            "--output",
            str(experiment_output),
            "--model-project",
            str(experiment_models),
        ]
        if args.epochs is not None:
            command.extend(["--epochs", str(args.epochs)])
        if args.device:
            command.extend(["--device", args.device])
        if args.resume is not None:
            command.append("--resume" if args.resume else "--no-resume")
        return profile, (
            _cli_stage(
                "train_yolo_synthetic",
                "scripts.run_experiments",
                command,
                dependencies=("torch", "ultralytics"),
                expensive=True,
            ),
        )

    if args.command == "evaluate":
        command = [
            "--report-dir",
            str(report_dir),
            "--dataset-root",
            str(configured_dataset_root),
        ]
        return profile, (
            _cli_stage(
                "evaluate_and_report",
                "src.pipeline.reporting",
                command,
                outputs=(report_dir / "research_report.json",),
            ),
        )

    raise PipelineError(f"No direct pipeline handler for command {args.command!r}.")


def _run_direct(args: argparse.Namespace) -> int:
    profile, stages = _direct_stages(args)
    for stage in stages:
        result = run_single_stage(
            stage,
            profile=profile,
            dry_run=args.dry_run,
            yes=getattr(args, "yes", False),
        )
        if result != 0:
            return result
    return 0


def _run_status(args: argparse.Namespace) -> int:
    profile = _profile(args)
    if args.state_file:
        state_file = Path(args.state_file).expanduser().resolve()
    else:
        config = load_config(profile)
        state_file = (
            _configured_path(config["paths"]["reports"])
            / f"pipeline_state_{profile}.json"
        )
    print(json.dumps(read_pipeline_status(state_file), indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        if args.command == "config":
            config = load_config(args.profile)
            import yaml

            print(yaml.safe_dump(config, sort_keys=False), end="")
            return 0
        if args.command == "system-info":
            print(json.dumps(_system_info(), indent=2))
            return 0
        if args.command == "run-all":
            return run_pipeline(
                profile=_profile(args),
                dataset_root=args.input,
                prepared_dir=args.prepared_dir,
                detection_dir=args.detection_dir,
                synthetic_dir=args.synthetic_dir,
                checkpoint_dir=args.checkpoint_dir,
                report_dir=args.report_dir,
                log_dir=args.log_dir,
                yolo_dir=args.yolo_dir,
                state_file=args.state_file,
                classifier_plugin=args.classifier_plugin,
                dry_run=args.dry_run,
                resume=args.resume,
                yes=args.yes,
            )
        if args.command == "status":
            return _run_status(args)
        if args.command:
            return _run_direct(args)
        parser.print_help()
        return 0
    except (
        ConfigError,
        PipelineError,
        FileNotFoundError,
        OSError,
        ValueError,
    ) as error:
        logger.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
