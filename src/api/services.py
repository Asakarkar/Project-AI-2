"""Backend services for safe storage access, inference, and asynchronous commands."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import importlib.util
import json
import logging
import math
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Sequence

from src.api.config import APISettings
from src.api.jobs import JobCapacityError, JobManager
from src.api.model_store import (
    InferenceModelCache,
    ModelCatalog,
    ModelNotFoundError,
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_CONDITIONS = {
    "low_illumination",
    "infrared_grayscale",
    "moonlight",
    "fog",
    "rain",
}


class APIServiceError(RuntimeError):
    def __init__(self, detail: str, *, status_code: int = 400):
        super().__init__(detail)
        self.status_code = status_code


class APIService:
    def __init__(self, settings: APISettings):
        self.settings = settings
        self.jobs = JobManager(
            settings.storage_dir,
            max_workers=settings.job_workers,
            max_jobs=settings.max_jobs,
        )
        self.models = ModelCatalog(settings)
        self.model_cache = InferenceModelCache(settings, self.models)
        self._gpu_lock = threading.Lock()

    @property
    def allowed_roots(self) -> tuple[Path, ...]:
        return (
            self.settings.dataset_root,
            self.settings.extracted_dir,
            self.settings.processed_dir,
            self.settings.synthetic_dir,
            self.settings.checkpoints_dir,
            self.settings.yolo_dir,
        )

    def resolve_path(
        self,
        value: str | Path,
        *,
        roots: Sequence[Path] | None = None,
        must_exist: bool = True,
        kind: str | None = None,
    ) -> Path:
        raw_path = Path(value).expanduser()
        try:
            path = raw_path.resolve(strict=must_exist)
        except OSError as error:
            raise APIServiceError(
                f"Cannot resolve requested path: {error}",
                status_code=404 if must_exist else 400,
            ) from error
        allowed_roots = tuple(root.resolve() for root in (roots or self.allowed_roots))
        if not any(path == root or path.is_relative_to(root) for root in allowed_roots):
            raise APIServiceError(
                "Path is outside the configured dataset/model storage roots.",
                status_code=403,
            )
        if must_exist and not path.exists():
            raise APIServiceError(f"Path does not exist: {path}", status_code=404)
        if kind == "file" and not path.is_file():
            raise APIServiceError(f"Expected a file: {path}", status_code=422)
        if kind == "directory" and not path.is_dir():
            raise APIServiceError(f"Expected a directory: {path}", status_code=422)
        return path

    def resolve_image(
        self,
        value: str | Path,
        *,
        roots: Sequence[Path] | None = None,
    ) -> Path:
        path = self.resolve_path(value, roots=roots, kind="file")
        if path.suffix.lower() not in SUPPORTED_IMAGES:
            raise APIServiceError(
                f"Unsupported image format: {path.suffix or '(none)'}",
                status_code=415,
            )
        return path

    @staticmethod
    def _species_labels(value: str | None) -> list[str]:
        if not value:
            return []
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return [item.strip() for item in value.split(",") if item.strip()]
        if isinstance(decoded, list):
            return [str(item) for item in decoded if item is not None]
        return [str(decoded)] if decoded is not None else []

    def _manifest_image_path(self, value: str | None) -> Path | None:
        if not value:
            return None
        requested = Path(value).expanduser()
        candidates = (
            (requested,)
            if requested.is_absolute()
            else tuple(
                root / requested
                for root in (
                    self.settings.dataset_root,
                    self.settings.extracted_dir,
                    self.settings.processed_dir,
                    self.settings.synthetic_dir,
                )
            )
        )
        for candidate in candidates:
            try:
                return self.resolve_image(candidate)
            except APIServiceError:
                continue
        return None

    def _manifest_file_path(self, value: str | None) -> Path | None:
        if not value:
            return None
        requested = Path(value).expanduser()
        candidates = (
            (requested,)
            if requested.is_absolute()
            else tuple(
                root / requested
                for root in (
                    self.settings.dataset_root,
                    self.settings.extracted_dir,
                    self.settings.processed_dir,
                    self.settings.synthetic_dir,
                )
            )
        )
        for candidate in candidates:
            try:
                return self.resolve_path(candidate, kind="file")
            except APIServiceError:
                continue
        return None

    def list_dataset_images(
        self,
        *,
        species: str | None = None,
        domain: str | None = None,
        split: str | None = None,
        page: int = 1,
        page_size: int = 24,
    ) -> dict[str, Any]:
        if not self.settings.manifest_path.is_file():
            raise APIServiceError(
                f"Dataset manifest is not available: {self.settings.manifest_path}",
                status_code=404,
            )
        if page < 1 or page_size < 1 or page_size > 100:
            raise APIServiceError("page must be positive and page_size must be in [1, 100].")
        species_filter = species.casefold().strip() if species else None
        domain_filter = domain.casefold().strip() if domain else None
        split_filter = split.casefold().strip() if split else None
        offset = (page - 1) * page_size
        total = 0
        items: list[dict[str, Any]] = []
        try:
            with self.settings.manifest_path.open(
                "r", encoding="utf-8-sig", newline=""
            ) as file:
                for row in csv.DictReader(file):
                    labels = self._species_labels(row.get("species"))
                    row_domain = (row.get("domain") or "unknown").casefold()
                    row_split = (row.get("dataset_split") or "unknown").casefold()
                    if species_filter and not any(
                        species_filter == label.casefold() for label in labels
                    ):
                        continue
                    if domain_filter and domain_filter != row_domain:
                        continue
                    if split_filter and split_filter != row_split:
                        continue
                    if total >= offset and len(items) < page_size:
                        resolved_path = self._manifest_image_path(row.get("image_path"))
                        resolved_annotation = self._manifest_file_path(
                            row.get("annotation_path")
                        )
                        identity = row.get("checksum") or hashlib.sha256(
                            str(row.get("image_path", "")).encode("utf-8")
                        ).hexdigest()
                        try:
                            width = int(row["image_width"]) if row.get("image_width") else None
                        except ValueError:
                            width = None
                        try:
                            height = int(row["image_height"]) if row.get("image_height") else None
                        except ValueError:
                            height = None
                        try:
                            file_size = int(row["file_size"]) if row.get("file_size") else None
                        except ValueError:
                            file_size = None
                        items.append(
                            {
                                "id": identity,
                                "image_path": row.get("image_path"),
                                "resolved_path": (
                                    str(resolved_path) if resolved_path is not None else None
                                ),
                                "image_filename": row.get("image_filename"),
                                "species": labels,
                                "domain": row_domain,
                                "image_width": width,
                                "image_height": height,
                                "file_size": file_size,
                                "annotation_path": row.get("annotation_path") or None,
                                "resolved_annotation_path": (
                                    str(resolved_annotation)
                                    if resolved_annotation is not None
                                    else None
                                ),
                                "annotation_format": row.get("annotation_format") or None,
                                "dataset_split": row_split,
                                "source_dataset": row.get("source_dataset") or None,
                                "capture_timestamp": row.get("capture_timestamp") or None,
                                "camera_id": row.get("camera_id") or None,
                            }
                        )
                    total += 1
        except (OSError, UnicodeError, csv.Error) as error:
            raise APIServiceError(
                f"Cannot read dataset manifest {self.settings.manifest_path}: {error}",
                status_code=500,
            ) from error
        return {
            "items": items,
            "page": page,
            "page_size": page_size,
            "total": total,
        }

    def read_annotation(self, value: str) -> dict[str, Any]:
        path = self.resolve_path(value, kind="file")
        if path.suffix.lower() not in {".txt", ".json", ".csv"}:
            raise APIServiceError("Unsupported annotation file format.", status_code=415)
        if path.stat().st_size > 1_000_000:
            raise APIServiceError(
                "Annotation file exceeds the 1 MB preview limit.",
                status_code=413,
            )
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise APIServiceError(
                f"Cannot read annotation file {path}: {error}",
                status_code=422,
            ) from error
        return {
            "path": str(path),
            "format": path.suffix.lower().lstrip("."),
            "content": content,
        }

    def generation_statistics(self) -> dict[str, Any]:
        generated_ids: set[str] = set()
        species_counts: dict[str, int] = {}
        manifests = sorted(self.settings.synthetic_dir.rglob("generation_manifest.csv"))
        for manifest in manifests:
            try:
                with manifest.open("r", encoding="utf-8-sig", newline="") as file:
                    for row in csv.DictReader(file):
                        image_id = row.get("generated_image_id")
                        image_path = row.get("generated_image_path")
                        resolved_image = self._manifest_image_path(image_path)
                        if not image_id or image_id in generated_ids or resolved_image is None:
                            continue
                        generated_ids.add(image_id)
                        for label in self._species_labels(row.get("species")):
                            species_counts[label] = species_counts.get(label, 0) + 1
            except (OSError, UnicodeError, csv.Error) as error:
                logger.warning("Cannot read generation manifest %s: %s", manifest, error)
        return {
            "total_synthetic_images": len(generated_ids),
            "images_by_species": dict(sorted(species_counts.items())),
            "manifest_count": len(manifests),
        }

    def list_generation_images(
        self,
        *,
        page: int = 1,
        page_size: int = 24,
        species: str | None = None,
    ) -> dict[str, Any]:
        if page < 1 or page_size < 1 or page_size > 100:
            raise APIServiceError("page must be positive and page_size must be in [1, 100].")
        species_filter = species.casefold().strip() if species else None
        offset = (page - 1) * page_size
        total = 0
        items: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        manifests = sorted(self.settings.synthetic_dir.rglob("generation_manifest.csv"))
        for manifest in manifests:
            try:
                with manifest.open("r", encoding="utf-8-sig", newline="") as file:
                    for row in csv.DictReader(file):
                        image_id = row.get("generated_image_id")
                        if not image_id or image_id in seen_ids:
                            continue
                        generated_path = self._manifest_image_path(
                            row.get("generated_image_path")
                        )
                        if generated_path is None:
                            continue
                        labels = self._species_labels(row.get("species"))
                        if species_filter and not any(
                            species_filter == label.casefold() for label in labels
                        ):
                            continue
                        seen_ids.add(image_id)
                        if total >= offset and len(items) < page_size:
                            source_path = self._manifest_image_path(
                                row.get("source_image_path")
                            )
                            items.append(
                                {
                                    "generated_image_id": image_id,
                                    "generated_image_path": str(generated_path),
                                    "source_image_id": row.get("source_image_id"),
                                    "source_image_path": (
                                        str(source_path) if source_path else None
                                    ),
                                    "species": labels,
                                    "domain": row.get("domain") or "unknown",
                                    "model_checkpoint": row.get("model_checkpoint"),
                                    "generation_timestamp": row.get(
                                        "generation_timestamp"
                                    ),
                                    "validation_status": row.get(
                                        "validation_status"
                                    ),
                                    "generation_settings": row.get(
                                        "generation_settings"
                                    ),
                                }
                            )
                        total += 1
            except (OSError, UnicodeError, csv.Error) as error:
                logger.warning("Cannot read generation manifest %s: %s", manifest, error)
        items.sort(
            key=lambda item: str(item.get("generation_timestamp") or ""),
            reverse=True,
        )
        return {
            "items": items,
            "page": page,
            "page_size": page_size,
            "total": total,
        }

    def resolve_model(self, model_id: str, *, task: str | None = None) -> dict[str, Any]:
        try:
            model = self.models.get_model(model_id)
        except ModelNotFoundError as error:
            raise APIServiceError(str(error), status_code=404) from error
        if task and model["task"] != task:
            raise APIServiceError(
                f"Model {model_id} is for {model['task']}, not {task}.",
                status_code=422,
            )
        return model

    @staticmethod
    def _require_dependencies(packages: Sequence[str]) -> None:
        missing = []
        for package in packages:
            try:
                available = importlib.util.find_spec(package) is not None
            except (ImportError, ModuleNotFoundError, ValueError):
                available = False
            if not available:
                missing.append(package)
        if missing:
            raise APIServiceError(
                "Missing runtime dependency(s): "
                + ", ".join(missing)
                + ". Install the project's optional training/API extras as appropriate.",
                status_code=503,
            )

    def _job_command(
        self,
        kind: str,
        command: Sequence[str],
        *,
        dependencies: Sequence[str],
    ) -> dict[str, Any]:
        self._require_dependencies(dependencies)
        resolved_command = tuple(str(item) for item in command)

        def work(job_id: str, log_path: Path) -> dict[str, Any]:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("w", encoding="utf-8") as log_file:
                log_file.write(f"job_id={job_id}\n")
                log_file.write("command=" + json.dumps(resolved_command) + "\n")
                log_file.flush()
                try:
                    with self._gpu_lock:
                        completed = subprocess.run(
                            resolved_command,
                            cwd=PROJECT_ROOT,
                            env={
                                **os.environ,
                                "WILDLIFE_PROFILE": self.settings.profile,
                            },
                            stdout=log_file,
                            stderr=subprocess.STDOUT,
                            check=False,
                        )
                except OSError as error:
                    log_file.write(f"process_start_error={error}\n")
                    raise RuntimeError(f"Cannot start {kind} job: {error}") from error
            if completed.returncode != 0:
                raise RuntimeError(
                    f"{kind} command failed with exit code {completed.returncode}; "
                    f"inspect the job log at {log_path}."
                )
            return {
                "exit_code": completed.returncode,
                "log_path": str(log_path),
            }

        try:
            return self.jobs.submit(kind, work)
        except JobCapacityError as error:
            raise APIServiceError(str(error), status_code=429) from error

    def submit_generation(self, request: Any) -> dict[str, Any]:
        self._require_dependencies(("torch",))
        model = self.resolve_model(request.checkpoint_id, task="cyclegan")
        input_path = self.resolve_path(request.input_path)
        if input_path.is_file() and input_path.suffix.lower() not in SUPPORTED_IMAGES:
            raise APIServiceError("Input file is not a supported image.", status_code=415)
        if not input_path.is_file() and not input_path.is_dir():
            raise APIServiceError("Input must be an image or directory.", status_code=422)

        output_dir = (
            self.resolve_path(
                request.output_dir,
                roots=(self.settings.synthetic_dir,),
                must_exist=False,
            )
            if request.output_dir
            else self.settings.synthetic_dir
        )
        if request.source_manifest:
            source_manifest = self.resolve_path(
                request.source_manifest,
                roots=(self.settings.processed_dir,),
                kind="file",
            )
        else:
            source_manifest = None

        conditions = list(request.conditions)
        if len(set(conditions)) != len(conditions):
            raise APIServiceError("Generation conditions must not be duplicated.")
        intensities = dict(request.condition_intensity)
        for name, value in intensities.items():
            if name not in SUPPORTED_CONDITIONS or name not in conditions:
                raise APIServiceError(
                    f"Intensity must refer to a selected condition: {name}"
                )
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise APIServiceError(
                    f"Condition intensity for {name} must be finite and in [0, 1]."
                )

        def work(job_id: str, log_path: Path) -> dict[str, Any]:
            from scripts.generate_synthetic import _read_source_metadata
            from src.generation.batch_generator import BatchImageGenerator
            from src.generation.condition_manager import ConditionManager

            with self._gpu_lock:
                generator = self.model_cache.cycle_generator(
                    request.checkpoint_id,
                    device=request.device,
                    resolution=request.resolution,
                )
                output_format = self.settings.output_format.lower().lstrip(".")
                if output_format not in {"jpg", "jpeg", "png", "webp"}:
                    raise ValueError(
                        f"Unsupported configured output format: {output_format}"
                    )
                provenance = (
                    _read_source_metadata(source_manifest)
                    if source_manifest is not None
                    else None
                )
                result = BatchImageGenerator(
                    generator,
                    output_dir,
                    output_format=output_format,
                    condition_manager=ConditionManager(),
                ).generate(
                    input_path,
                    species=request.species,
                    source_metadata_by_path=provenance,
                    conditions=conditions,
                    condition_settings=intensities,
                    seed=self.settings.seed,
                    resume=request.resume,
                )
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            return result

        try:
            return self.jobs.submit("generation", work)
        except JobCapacityError as error:
            raise APIServiceError(str(error), status_code=429) from error

    def _data_yaml(self, value: str | None) -> Path:
        candidate = (
            value
            if value
            else str(self.settings.processed_dir / "detection" / "data.yaml")
        )
        path = self.resolve_path(
            candidate,
            roots=(self.settings.processed_dir,),
            kind="file",
        )
        if path.suffix.lower() not in {".yaml", ".yml"}:
            raise APIServiceError("Detection data must be a YAML file.", status_code=415)
        return path

    def submit_training(self, request: Any) -> dict[str, Any]:
        profile_arg = ["--profile", self.settings.profile]
        if request.mode == "cyclegan":
            data_dir = (
                self.resolve_path(
                    request.data_dir,
                    roots=(self.settings.processed_dir,),
                    kind="directory",
                )
                if request.data_dir
                else self.settings.processed_dir
                / self.settings.dataset_root.name
                / "cyclegan"
            )
            if not (data_dir / "species_manifest.csv").is_file():
                raise APIServiceError(
                    f"CycleGAN manifest is missing: {data_dir / 'species_manifest.csv'}",
                    status_code=422,
                )
            command = [
                sys.executable,
                "-m",
                "scripts.train_cyclegan",
                *profile_arg,
                "--data-dir",
                str(data_dir),
                "--checkpoint-dir",
                str(self.settings.checkpoints_dir / "cyclegan" / self.settings.profile),
                "--log-dir",
                str(self.settings.logs_dir / "cyclegan" / self.settings.profile),
            ]
            dependencies = ("torch",)
            kind = "training_cyclegan"
        else:
            data_yaml = self._data_yaml(request.data_yaml)
            if request.mode == "baseline":
                command = [
                    sys.executable,
                    "-m",
                    "scripts.train_yolo",
                    *profile_arg,
                    "--data-yaml",
                    str(data_yaml),
                    "--project",
                    str(self.settings.yolo_dir),
                    "--report",
                    str(self.settings.reports_dir / "baseline_metrics.json"),
                ]
                dependencies = ("torch", "ultralytics")
                kind = "training_baseline"
            else:
                command = self._experiment_command(
                    data_yaml,
                    model=request.model,
                    ratios=getattr(request, "ratios", None),
                    epochs=request.epochs,
                    device=request.device,
                    resume=request.resume,
                )
                dependencies = ("torch", "ultralytics")
                kind = "training_synthetic_experiments"
            if request.mode == "baseline" and request.model:
                command.extend(["--model", request.model])

        if request.mode == "cyclegan":
            if request.batch_size is not None:
                command.extend(["--batch-size", str(request.batch_size)])
            if request.workers is not None:
                command.extend(["--workers", str(request.workers)])
        elif request.batch_size is not None:
            command.extend(["--batch-size", str(request.batch_size)])
        if request.mode != "cyclegan" and request.workers is not None:
            command.extend(["--workers", str(request.workers)])
        if request.epochs is not None:
            command.extend(["--epochs", str(request.epochs)])
        if request.device:
            command.extend(["--device", request.device])
        if request.mode != "synthetic":
            command.append("--resume" if request.resume else "--no-resume")
        return self._job_command(kind, command, dependencies=dependencies)

    def _experiment_command(
        self,
        data_yaml: Path,
        *,
        model: str | None = None,
        ratios: Sequence[float] | None = None,
        epochs: int | None = None,
        device: str | None = None,
        resume: bool = True,
    ) -> list[str]:
        command = [
            sys.executable,
            "-m",
            "scripts.run_experiments",
            "--profile",
            self.settings.profile,
            "--input",
            str(data_yaml),
            "--output",
            str(self.settings.reports_dir / "experiments"),
            "--model-project",
            str(self.settings.yolo_dir / "experiments"),
        ]
        if ratios:
            normalized = self._validate_ratios(ratios)
            command.extend(
                ["--ratios", ",".join(f"{ratio:g}" for ratio in normalized)]
            )
        if model:
            command.extend(["--model", model])
        if epochs is not None:
            command.extend(["--epochs", str(epochs)])
        if device:
            command.extend(["--device", device])
        command.append("--resume" if resume else "--no-resume")
        return command

    @staticmethod
    def _validate_ratios(ratios: Sequence[float]) -> tuple[float, ...]:
        values = tuple(float(value) for value in ratios)
        if (
            not values
            or any(not math.isfinite(value) or value < 0 for value in values)
            or len(set(values)) != len(values)
            or 0.0 not in values
        ):
            raise APIServiceError(
                "Experiment ratios must be unique, finite, non-negative, and include 0."
            )
        return values

    def submit_experiment(self, request: Any) -> dict[str, Any]:
        data_yaml = self._data_yaml(request.data_yaml)
        command = self._experiment_command(
            data_yaml,
            model=request.model,
            ratios=request.ratios,
            epochs=request.epochs,
            device=request.device,
            resume=request.resume,
        )
        return self._job_command(
            "experiment",
            command,
            dependencies=("torch", "ultralytics"),
        )

    async def predict(
        self,
        request: Any,
        *,
        image_roots: Sequence[Path] | None = None,
    ) -> dict[str, Any]:
        model = self.resolve_model(request.model_id, task="detection")
        image_path = self.resolve_image(request.image_path, roots=image_roots)

        def infer() -> list[dict[str, Any]]:
            adapter = self.model_cache.detector(model["id"])
            with self._gpu_lock:
                return list(
                    adapter.predict(
                        model["path"],
                        [image_path],
                        image_size=request.image_size or self.settings.image_size,
                        batch_size=1,
                        device=self.settings.device,
                        confidence=request.confidence,
                        iou=request.iou,
                    )
                )

        try:
            self._require_dependencies(("torch", "ultralytics"))
            predictions = await asyncio.to_thread(infer)
        except APIServiceError:
            raise
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            raise APIServiceError(str(error), status_code=422) from error

        names = self._class_names()
        for prediction in predictions:
            for detection in prediction["detections"]:
                detection["class_name"] = names.get(detection["class_id"])
        return {
            "model_id": model["id"],
            "image_path": str(image_path),
            "predictions": predictions,
        }

    def _class_names(self) -> dict[int, str]:
        data_yaml = self.settings.processed_dir / "detection" / "data.yaml"
        if not data_yaml.is_file():
            return {}
        try:
            import yaml

            document = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            logger.exception("Could not read YOLO class names from %s.", data_yaml)
            return {}
        names = document.get("names") if isinstance(document, dict) else None
        if isinstance(names, list):
            return {index: str(name) for index, name in enumerate(names)}
        if isinstance(names, dict):
            try:
                return {int(index): str(name) for index, name in names.items()}
            except (TypeError, ValueError):
                logger.warning("Ignoring malformed class names in %s.", data_yaml)
        return {}

    def read_json_report(self, filename: str) -> Any | None:
        path = self.settings.reports_dir / filename
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise APIServiceError(
                f"Cannot read report {path}: {error}",
                status_code=500,
            ) from error

    def read_csv_report(self, filename: str) -> list[dict[str, Any]] | None:
        path = self.settings.reports_dir / filename
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
        except OSError as error:
            raise APIServiceError(
                f"Cannot read report {path}: {error}",
                status_code=500,
            ) from error
        for row in rows:
            for key, value in row.items():
                if key == "image_count":
                    try:
                        row[key] = int(value)
                    except (TypeError, ValueError):
                        row[key] = None
        return rows

    def read_job_log(self, job_id: str) -> dict[str, Any]:
        record = self.jobs.get(job_id)
        path = self.resolve_path(
            record["log_path"],
            roots=(self.jobs.storage_dir,),
            must_exist=False,
        )
        if not path.is_file():
            return {"job_id": job_id, "lines": []}
        try:
            with path.open("rb") as file:
                file.seek(0, os.SEEK_END)
                end = file.tell()
                file.seek(max(0, end - 64 * 1024))
                content = file.read().decode("utf-8", errors="replace")
        except OSError as error:
            raise APIServiceError(
                f"Cannot read job log {path}: {error}",
                status_code=500,
            ) from error
        return {
            "job_id": job_id,
            "lines": content.splitlines()[-200:],
            "truncated": end > 64 * 1024,
        }

    def read_training_curves(self) -> dict[str, Any]:
        roots = (self.settings.logs_dir, self.settings.yolo_dir)
        event_dirs: dict[Path, Path] = {}
        for root in roots:
            if not root.is_dir():
                continue
            for event_file in root.rglob("events.out.tfevents.*"):
                resolved = event_file.resolve()
                try:
                    relative = resolved.relative_to(root.resolve())
                except ValueError:
                    logger.warning("Ignoring TensorBoard event outside configured root: %s", event_file)
                    continue
                if event_file.is_file():
                    event_dirs[event_file.parent.resolve()] = root.resolve()
        if not event_dirs:
            return {"status": "not_available", "runs": [], "errors": []}
        try:
            from tensorboard.backend.event_processing.event_accumulator import (
                EventAccumulator,
            )
        except ImportError:
            return {
                "status": "not_available",
                "runs": [],
                "errors": ["Install the training extra to read TensorBoard event files."],
            }

        recent_dirs = sorted(
            event_dirs,
            key=lambda path: path.stat().st_mtime if path.exists() else 0,
            reverse=True,
        )[:8]
        runs: list[dict[str, Any]] = []
        errors: list[str] = []
        for directory in recent_dirs:
            try:
                root = event_dirs[directory]
                run_name = directory.relative_to(root).as_posix()
                accumulator = EventAccumulator(
                    str(directory),
                    size_guidance={"scalars": 1000},
                )
                accumulator.Reload()
                tags = accumulator.Tags().get("scalars", [])[:40]
                for tag in tags:
                    events = accumulator.Scalars(tag)
                    points = [
                        {"step": int(event.step), "value": float(event.value)}
                        for event in events
                        if math.isfinite(float(event.value))
                    ]
                    if len(points) > 400:
                        stride = math.ceil(len(points) / 400)
                        points = points[::stride]
                        if events and points[-1]["step"] != int(events[-1].step):
                            final_event = events[-1]
                            if math.isfinite(float(final_event.value)):
                                points.append(
                                    {
                                        "step": int(final_event.step),
                                        "value": float(final_event.value),
                                    }
                                )
                    runs.append(
                        {
                            "run": run_name,
                            "tag": tag,
                            "points": points,
                        }
                    )
            except (OSError, RuntimeError, ValueError) as error:
                errors.append(f"{directory}: {error}")
                logger.warning("Cannot read TensorBoard run %s: %s", directory, error)
        return {
            "status": "available" if runs else "not_available",
            "runs": runs,
            "errors": errors,
        }

    def shutdown(self) -> None:
        self.jobs.shutdown()
        self.model_cache.clear()
