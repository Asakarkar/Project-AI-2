"""Configured model catalog and bounded inference-model cache."""

from __future__ import annotations

import hashlib
import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from src.api.config import APISettings

logger = logging.getLogger(__name__)


class ModelNotFoundError(LookupError):
    """Raised when a requested model ID is absent from configured model roots."""


class ModelCatalog:
    def __init__(self, settings: APISettings):
        self.settings = settings
        self._roots = (
            ("cyclegan", settings.checkpoints_dir),
            ("detection", settings.yolo_dir),
        )

    def list_models(self) -> list[dict[str, Any]]:
        models: list[dict[str, Any]] = []
        for task, root in self._roots:
            if not root.is_dir():
                continue
            for candidate in root.rglob("*.pt"):
                resolved = candidate.resolve()
                try:
                    relative = resolved.relative_to(root.resolve())
                except ValueError:
                    logger.warning("Ignoring model outside configured root: %s", candidate)
                    continue
                identity = f"{task}\0{relative.as_posix()}"
                model_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
                try:
                    stat = resolved.stat()
                except OSError as error:
                    logger.warning("Cannot inspect model %s: %s", resolved, error)
                    continue
                models.append(
                    {
                        "id": model_id,
                        "name": resolved.stem,
                        "task": task,
                        "path": str(resolved),
                        "relative_path": relative.as_posix(),
                        "size_bytes": stat.st_size,
                        "modified_at": stat.st_mtime,
                    }
                )
        return sorted(models, key=lambda item: (item["task"], item["relative_path"]))

    def get_model(self, model_id: str) -> dict[str, Any]:
        for model in self.list_models():
            if model["id"] == model_id:
                return model
        raise ModelNotFoundError(f"Model was not found: {model_id}")

    def metrics(self, model_id: str) -> dict[str, Any]:
        model = self.get_model(model_id)
        candidates: list[Path] = []
        if model["task"] == "detection":
            parts = Path(model["relative_path"]).parts
            if "experiments" in parts:
                index = parts.index("experiments")
                if index + 1 < len(parts):
                    trial = parts[index + 1]
                    candidates.append(
                        self.settings.reports_dir
                        / "experiments"
                        / "trials"
                        / trial
                        / "detection_metrics.json"
                    )
            if "baseline" in parts:
                candidates.append(self.settings.reports_dir / "baseline_metrics.json")
        candidates.extend(
            (
                Path(model["path"]).parent / "metrics.json",
                Path(model["path"]).parent.parent / "metrics.json",
            )
        )
        for candidate in candidates:
            if candidate.is_file():
                try:
                    import json

                    return {
                        "model_id": model_id,
                        "status": "available",
                        "metrics_path": str(candidate.resolve()),
                        "metrics": json.loads(candidate.read_text(encoding="utf-8")),
                    }
                except (OSError, ValueError) as error:
                    raise RuntimeError(
                        f"Cannot read metrics for model {model_id}: {error}"
                    ) from error
        return {
            "model_id": model_id,
            "status": "not_available",
            "metrics_path": None,
            "metrics": None,
        }


class InferenceModelCache:
    """Load inference models on demand and retain a bounded LRU cache."""

    def __init__(self, settings: APISettings, catalog: ModelCatalog):
        self.settings = settings
        self.catalog = catalog
        self._lock = threading.RLock()
        self._models: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

    def _cached(self, key: tuple[Any, ...], factory):
        with self._lock:
            model = self._models.get(key)
            if model is not None:
                self._models.move_to_end(key)
                return model
            model = factory()
            self._models[key] = model
            self._models.move_to_end(key)
            while len(self._models) > self.settings.model_cache_size:
                _old_key, old_model = self._models.popitem(last=False)
                del old_model
            return model

    @staticmethod
    def _file_key(path: Path) -> tuple[str, int, int]:
        stat = path.stat()
        return str(path.resolve()), stat.st_size, stat.st_mtime_ns

    def detector(self, model_id: str):
        model = self.catalog.get_model(model_id)
        if model["task"] != "detection":
            raise ValueError(f"Model {model_id} is not a detection checkpoint.")
        path = Path(model["path"])
        key = ("detection", *self._file_key(path))

        def create():
            from src.models.yolo_adapter import UltralyticsYOLOAdapter

            return UltralyticsYOLOAdapter(str(path), pretrained=False)

        return self._cached(key, create)

    def cycle_generator(
        self,
        model_id: str,
        *,
        device: str | None = None,
        resolution: int | None = None,
    ):
        model = self.catalog.get_model(model_id)
        if model["task"] != "cyclegan":
            raise ValueError(f"Model {model_id} is not a CycleGAN checkpoint.")
        path = Path(model["path"])
        target_device = device or "auto"
        target_resolution = resolution or self.settings.image_size
        key = (
            "cyclegan",
            *self._file_key(path),
            self.settings.profile,
            target_device,
            target_resolution,
        )

        def create():
            import yaml

            from src.generation.image_generator import ImageGenerator

            project_root = Path(__file__).resolve().parents[2]
            config_path = project_root / "configs" / "cyclegan.yaml"
            try:
                cycle_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError) as error:
                raise RuntimeError(
                    f"Cannot read CycleGAN model configuration {config_path}: {error}"
                ) from error
            if not isinstance(cycle_config, dict) or not isinstance(
                cycle_config.get("model"), dict
            ):
                raise ValueError("CycleGAN configuration requires a model mapping.")
            profile = self.settings.profile
            from src.utils.config import load_config

            profile_config = load_config(profile)
            model_config = dict(cycle_config["model"])
            model_config.update(profile_config.get("cyclegan", {}).get("model", {}))
            return ImageGenerator.from_checkpoint(
                path,
                model_config=model_config,
                resolution=target_resolution,
                resize_mode=profile_config["preprocessing"]["resize_mode"],
                device=target_device,
                amp=self.settings.amp,
                precision=self.settings.precision,
            )

        return self._cached(key, create)

    def clear(self) -> None:
        with self._lock:
            self._models.clear()
