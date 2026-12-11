"""Ultralytics adapter for configurable, offline YOLO detection training."""

from __future__ import annotations

from contextlib import contextmanager
import logging
import math
import threading
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch

logger = logging.getLogger(__name__)


@contextmanager
def _ultralytics_offline_mode() -> Iterator[None]:
    """Disable Ultralytics network checks and trackers for this operation only."""
    from matplotlib import font_manager
    from ultralytics import settings
    from ultralytics.data import utils as data_utils
    from ultralytics.utils import checks

    font_path = Path(
        font_manager.findfont("DejaVu Sans", fallback_to_default=False)
    ).resolve()
    if not font_path.is_file():
        raise FileNotFoundError(
            "An installed local TrueType font is required for offline Ultralytics use."
        )

    original_settings = dict(settings)
    original_online = checks.ONLINE
    original_font = data_utils.FONT
    original_unicode_font = data_utils.FONT_UNICODE
    offline_settings = {
        "sync": False,
        "clearml": False,
        "comet": False,
        "dvc": False,
        "mlflow": False,
        "raytune": False,
        "wandb": False,
        "tensorboard": False,
    }
    dict.update(settings, offline_settings)
    checks.ONLINE = False
    data_utils.FONT = str(font_path)
    data_utils.FONT_UNICODE = str(font_path)
    try:
        yield
    finally:
        checks.ONLINE = original_online
        data_utils.FONT = original_font
        data_utils.FONT_UNICODE = original_unicode_font
        dict.clear(settings)
        dict.update(settings, original_settings)


class UltralyticsYOLOAdapter:
    """Wrap Ultralytics model construction, training, and validation."""

    def __init__(
        self,
        model_spec: str,
        *,
        pretrained: bool = False,
        pretrained_weights: str | Path | None = None,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Ultralytics is required for YOLO training. Install the project's "
                "YOLO extra or select another configured model adapter."
            ) from error

        model_path = Path(model_spec).expanduser()
        is_explicit_file = (
            model_path.is_absolute()
            or model_path.parent != Path(".")
            or model_path.is_file()
        )
        if model_path.suffix.lower() == ".pt" and (
            not is_explicit_file or not model_path.is_file()
        ):
            raise FileNotFoundError(
                f"YOLO checkpoint must be present locally; automatic downloads are "
                f"disabled: {model_spec}"
            )
        if is_explicit_file and not model_path.is_file():
            raise FileNotFoundError(f"YOLO model file does not exist: {model_path}")
        if not is_explicit_file and model_path.suffix.lower() != ".yaml":
            raise ValueError(
                "Model identifiers must be local YAML architectures or existing "
                "local .pt checkpoints."
            )
        if pretrained and pretrained_weights is None and model_path.suffix.lower() != ".pt":
            raise ValueError(
                "pretrained=true requires a local .pt model or an explicitly supplied "
                "local pretrained_weights file."
            )
        if pretrained_weights is not None:
            weights_path = Path(pretrained_weights).expanduser().resolve()
            if not weights_path.is_file():
                raise FileNotFoundError(
                    f"Pretrained YOLO weights must already exist locally: {weights_path}"
                )
        else:
            weights_path = None

        if model_path.suffix.lower() == ".pt" and weights_path is not None:
            raise ValueError(
                "Choose either a .pt model checkpoint or pretrained_weights, not both."
            )
        self._yolo_class = YOLO
        self.model_spec = str(model_path.resolve()) if is_explicit_file else model_spec
        self.pretrained = pretrained
        self.pretrained_weights = weights_path
        self.model = self._initialize_model()
        self._prediction_lock = threading.RLock()
        self._prediction_models: dict[str, Any] = {}
        if model_path.suffix.lower() == ".pt":
            self._prediction_models[str(model_path.resolve())] = self.model
        self.last_confusion_matrix = None

    def _initialize_model(self):
        if self.model_spec.lower().endswith(".pt"):
            return self._yolo_class(self.model_spec, task="detect")
        model = self._yolo_class(self.model_spec, task="detect")
        if self.pretrained_weights is not None:
            model.load(str(self.pretrained_weights))
        return model

    @staticmethod
    def _tensorboard_scalar(value: Any) -> float | None:
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return None
            value = value.detach().cpu().item()
        try:
            scalar = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return scalar if math.isfinite(scalar) else None

    def _tensorboard_callback(self, log_dir: Path):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as error:
            raise RuntimeError(
                "TensorBoard is required for YOLO training logs. Install tensorboard."
            ) from error
        writer = SummaryWriter(log_dir=str(log_dir))

        def log_epoch(trainer: Any) -> None:
            step = int(getattr(trainer, "epoch", 0)) + 1
            metrics = getattr(trainer, "metrics", {})
            if isinstance(metrics, dict):
                for name, value in metrics.items():
                    scalar = self._tensorboard_scalar(value)
                    if scalar is not None:
                        writer.add_scalar(f"validation/{name}", scalar, step)
            losses = getattr(trainer, "tloss", None)
            if isinstance(losses, torch.Tensor):
                losses = losses.detach().cpu().reshape(-1).tolist()
            names = getattr(trainer, "loss_names", ())
            if isinstance(losses, (list, tuple)) and isinstance(names, (list, tuple)):
                for name, value in zip(names, losses):
                    scalar = self._tensorboard_scalar(value)
                    if scalar is not None:
                        writer.add_scalar(f"train/{name}", scalar, step)
            writer.flush()

        return writer, log_epoch

    def train(self, options: Any) -> dict[str, Any]:
        run_dir = Path(options.project_dir) / options.run_name
        last_checkpoint = run_dir / "weights" / "last.pt"
        resumed = bool(options.resume and last_checkpoint.is_file())
        if options.resume and not resumed:
            logger.info("No YOLO last.pt checkpoint exists; starting a new run.")
        if resumed:
            self.model = self._yolo_class(str(last_checkpoint), task="detect")
            logger.info("Resuming YOLO training from %s", last_checkpoint)
        writer, callback = self._tensorboard_callback(run_dir / "tensorboard")
        self.model.add_callback("on_fit_epoch_end", callback)
        amp_enabled = bool(options.amp and str(options.device).lower() != "cpu")
        if options.amp and not amp_enabled:
            logger.info("Mixed precision is disabled for CPU YOLO training.")
        train_args = {
            "data": str(options.data_yaml),
            "project": str(options.project_dir),
            "name": options.run_name,
            "epochs": options.epochs,
            "batch": options.batch_size,
            "imgsz": options.image_size,
            "workers": options.workers,
            "device": options.device,
            "patience": options.patience,
            "amp": amp_enabled,
            "seed": options.seed,
            "deterministic": options.deterministic,
            "save": True,
            "save_period": options.save_period,
            "pretrained": False,
            "val": True,
            "plots": False,
            "exist_ok": True,
            "resume": resumed,
            "close_mosaic": options.close_mosaic,
        }
        try:
            with _ultralytics_offline_mode():
                train_result = self.model.train(**train_args)
        finally:
            writer.close()

        best_checkpoint = run_dir / "weights" / "best.pt"
        if not best_checkpoint.is_file():
            raise RuntimeError(
                f"YOLO training did not save its best checkpoint: {best_checkpoint}"
            )
        if not last_checkpoint.is_file():
            raise RuntimeError(
                f"YOLO training did not save its resumable checkpoint: {last_checkpoint}"
            )
        result_dict = getattr(train_result, "results_dict", {})
        return {
            "run_dir": str(run_dir.resolve()),
            "best_checkpoint": str(best_checkpoint.resolve()),
            "last_checkpoint": str(last_checkpoint.resolve()),
            "resumed": resumed,
            "training_results": (
                result_dict if isinstance(result_dict, dict) else {}
            ),
        }

    def evaluate(
        self,
        checkpoint: str | Path,
        *,
        data_yaml: str | Path,
        split: str,
        image_size: int,
        batch_size: int,
        workers: int,
        device: str,
        confidence: float,
        iou: float,
        max_det: int,
        project_dir: str | Path,
        run_name: str,
    ) -> Any:
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Cannot evaluate missing YOLO checkpoint: {checkpoint_path}"
            )
        with _ultralytics_offline_mode():
            model = self._yolo_class(str(checkpoint_path), task="detect")
            result = model.val(
                data=str(Path(data_yaml).resolve()),
                split=split,
                imgsz=image_size,
                batch=batch_size,
                workers=workers,
                device=device,
                conf=confidence,
                iou=iou,
                max_det=max_det,
                project=str(Path(project_dir) / run_name),
                name=f"evaluation-{split}",
                exist_ok=True,
                plots=False,
                save_json=False,
                verbose=False,
            )
            self.last_confusion_matrix = getattr(
                getattr(model, "validator", None),
                "confusion_matrix",
                None,
            )
        return result

    def predict(
        self,
        checkpoint: str | Path,
        images: Sequence[str | Path],
        *,
        image_size: int,
        batch_size: int,
        device: str,
        confidence: float,
        iou: float,
    ) -> Iterator[dict[str, Any]]:
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Cannot predict with missing YOLO checkpoint: {checkpoint_path}"
            )
        image_paths = [Path(path).expanduser().resolve() for path in images]
        missing = [path for path in image_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Cannot predict missing image(s): {missing[:5]}")
        if not image_paths:
            raise ValueError("YOLO prediction requires at least one image.")
        with self._prediction_lock:
            model = self._prediction_models.get(str(checkpoint_path))
            if model is None:
                model = self._yolo_class(str(checkpoint_path), task="detect")
                self._prediction_models[str(checkpoint_path)] = model
        with _ultralytics_offline_mode():
            for result in model.predict(
                source=[str(path) for path in image_paths],
                stream=True,
                imgsz=image_size,
                batch=batch_size,
                device=device,
                conf=confidence,
                iou=iou,
                save=False,
                verbose=False,
            ):
                boxes = getattr(result, "boxes", None)
                detections: list[dict[str, float | int]] = []
                if boxes is not None and len(boxes):
                    coordinates = boxes.xyxy.detach().cpu().tolist()
                    scores = boxes.conf.detach().cpu().tolist()
                    class_ids = boxes.cls.detach().cpu().tolist()
                    detections = [
                        {
                            "x1": float(box[0]),
                            "y1": float(box[1]),
                            "x2": float(box[2]),
                            "y2": float(box[3]),
                            "confidence": float(score),
                            "class_id": int(class_id),
                        }
                        for box, score, class_id in zip(
                            coordinates, scores, class_ids
                        )
                    ]
                yield {
                    "image_path": str(Path(result.path).resolve()),
                    "detections": detections,
                }
