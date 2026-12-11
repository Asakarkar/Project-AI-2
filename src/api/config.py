"""Environment-backed API settings derived from the project profiles."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from src.utils.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class APISettings:
    profile: str
    dataset_root: Path
    extracted_dir: Path
    processed_dir: Path
    synthetic_dir: Path
    checkpoints_dir: Path
    yolo_dir: Path
    manifest_path: Path
    reports_dir: Path
    logs_dir: Path
    storage_dir: Path
    cors_origins: tuple[str, ...]
    job_workers: int
    max_jobs: int
    model_cache_size: int
    image_size: int
    batch_size: int
    workers: int
    device: str
    amp: bool
    precision: str
    output_format: str
    seed: int

    @classmethod
    def from_env(cls, profile: str | None = None) -> "APISettings":
        selected_profile = (
            profile
            or os.environ.get("WILDLIFE_API_PROFILE")
            or os.environ.get("WILDLIFE_PROFILE")
            or "local"
        )
        config = load_config(selected_profile)
        paths = config["paths"]
        runtime = config["runtime"]
        data = config["data"]
        training = config["training"]
        yolo = config.get("yolo", {})
        if not isinstance(yolo, dict):
            yolo = {}

        dataset_root = _resolve_path(data["root"])
        logs_dir = _resolve_path(paths["logs"])
        storage_dir = _resolve_path(
            os.environ.get("WILDLIFE_API_STORAGE", str(logs_dir / "api"))
        )
        try:
            storage_dir.relative_to(dataset_root)
        except ValueError:
            pass
        else:
            raise ValueError("WILDLIFE_API_STORAGE must be outside the raw dataset.")

        origins = tuple(
            item.strip()
            for item in os.environ.get(
                "WILDLIFE_API_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
            ).split(",")
            if item.strip()
        )
        job_workers = int(os.environ.get("WILDLIFE_API_JOB_WORKERS", "1"))
        max_jobs = int(os.environ.get("WILDLIFE_API_MAX_JOBS", "100"))
        cache_size = int(os.environ.get("WILDLIFE_API_MODEL_CACHE_SIZE", "2"))
        if job_workers < 1 or max_jobs < 1 or cache_size < 1:
            raise ValueError(
                "API job workers, maximum jobs, and model cache size must be positive."
            )

        output_format = os.environ.get(
            "WILDLIFE_API_OUTPUT_FORMAT", "jpg"
        ).lower().lstrip(".")
        if output_format not in {"jpg", "jpeg", "png", "webp"}:
            raise ValueError(
                "WILDLIFE_API_OUTPUT_FORMAT must be jpg, jpeg, png, or webp."
            )

        return cls(
            profile=selected_profile,
            dataset_root=dataset_root,
            extracted_dir=_resolve_path(paths["extracted"]),
            processed_dir=_resolve_path(paths["processed"]),
            synthetic_dir=_resolve_path(paths["synthetic"]),
            checkpoints_dir=_resolve_path(paths["checkpoints"]),
            yolo_dir=_resolve_path(paths["yolo"]),
            manifest_path=_resolve_path(paths["manifests"]),
            reports_dir=_resolve_path(paths["reports"]),
            logs_dir=logs_dir,
            storage_dir=storage_dir,
            cors_origins=origins,
            job_workers=job_workers,
            max_jobs=max_jobs,
            model_cache_size=cache_size,
            image_size=int(yolo.get("image_size", data["image_size"])),
            batch_size=int(yolo.get("batch_size", data["batch_size"])),
            workers=int(yolo.get("workers", runtime["workers"])),
            device=str(yolo.get("device", runtime["device"])),
            amp=bool(yolo.get("amp", training["amp"])),
            precision=str(training["precision"]),
            output_format=output_format,
            seed=int(config["project"]["seed"]),
        )
