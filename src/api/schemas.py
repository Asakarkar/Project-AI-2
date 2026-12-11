"""Pydantic request schemas for the wildlife research API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat

Condition = Literal[
    "low_illumination",
    "infrared_grayscale",
    "moonlight",
    "fog",
    "rain",
]
YOLOModel = Literal[
    "yolo11n.yaml",
    "yolo11s.yaml",
    "yolo11m.yaml",
    "yolo11l.yaml",
    "yolo11x.yaml",
]


class GenerationRequest(BaseModel):
    input_path: str = Field(min_length=1, description="Existing image or directory path.")
    checkpoint_id: str = Field(min_length=1, description="CycleGAN model ID from /api/models.")
    output_dir: str | None = Field(
        default=None,
        description="Optional output directory contained by the configured synthetic root.",
    )
    source_manifest: str | None = Field(
        default=None,
        description="Optional prepared CycleGAN manifest carrying original source lineage.",
    )
    species: str | None = None
    conditions: list[Condition] = Field(default_factory=list)
    condition_intensity: dict[str, FiniteFloat] = Field(default_factory=dict)
    device: Literal["auto", "cpu", "cuda"] | None = None
    resolution: int | None = Field(default=None, ge=16, multiple_of=4)
    resume: bool = True


class DetectionRequest(BaseModel):
    model_id: str = Field(min_length=1, description="Detection model ID from /api/models.")
    image_path: str = Field(min_length=1, description="Existing image path under configured storage.")
    confidence: FiniteFloat = Field(default=0.25, ge=0.0, le=1.0)
    iou: FiniteFloat = Field(default=0.6, ge=0.0, le=1.0)
    image_size: int | None = Field(default=None, gt=0)


class TrainingStartRequest(BaseModel):
    mode: Literal["cyclegan", "baseline", "synthetic"]
    model: YOLOModel | None = None
    data_dir: str | None = None
    data_yaml: str | None = None
    ratios: list[FiniteFloat] | None = None
    epochs: int | None = Field(default=None, gt=0)
    batch_size: int | None = Field(default=None, gt=0)
    workers: int | None = Field(default=None, ge=0)
    device: str | None = None
    resume: bool = True


class ExperimentRunRequest(BaseModel):
    model: YOLOModel | None = None
    data_yaml: str | None = None
    ratios: list[FiniteFloat] | None = None
    epochs: int | None = Field(default=None, gt=0)
    device: str | None = None
    resume: bool = True

