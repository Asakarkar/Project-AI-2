"""Wildlife object-detection inference endpoint."""

from __future__ import annotations

import math
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

from src.api.routes.common import get_service
from src.api.schemas import DetectionRequest

router = APIRouter(prefix="/api/detection", tags=["detection"])
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@router.post("/predict")
async def predict(payload: DetectionRequest, request: Request) -> dict[str, Any]:
    return await get_service(request).predict(payload)


@router.post("/predict-upload")
async def predict_upload(
    request: Request,
    file: UploadFile = File(...),
    model_id: str = Form(..., min_length=1),
    confidence: float = Form(default=0.25),
    iou: float = Form(default=0.6),
    image_size: int | None = Form(default=None),
) -> dict[str, Any]:
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise HTTPException(status_code=422, detail="confidence must be finite and in [0, 1].")
    if not math.isfinite(iou) or not 0 <= iou <= 1:
        raise HTTPException(status_code=422, detail="iou must be finite and in [0, 1].")
    if image_size is not None and image_size < 1:
        raise HTTPException(status_code=422, detail="image_size must be positive.")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        raise HTTPException(status_code=415, detail="Unsupported image format.")

    upload_dir = get_service(request).settings.storage_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    image_path = upload_dir / f"{uuid.uuid4().hex}{suffix}"
    total_bytes = 0
    try:
        with image_path.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Image exceeds the 25 MB upload limit.",
                    )
                output.write(chunk)
        try:
            with Image.open(image_path) as image:
                if image.width * image.height > 100_000_000:
                    raise HTTPException(
                        status_code=413,
                        detail="Image dimensions exceed the supported upload limit.",
                    )
                image_format = image.format
                image.verify()
        except HTTPException:
            raise
        except (
            Image.DecompressionBombError,
            OSError,
            SyntaxError,
            UnidentifiedImageError,
            ValueError,
        ) as error:
            raise HTTPException(status_code=422, detail="Uploaded file is not a valid image.") from error
        expected_format = {
            ".jpg": "JPEG",
            ".jpeg": "JPEG",
            ".png": "PNG",
            ".webp": "WEBP",
        }[suffix]
        if image_format != expected_format:
            raise HTTPException(
                status_code=415,
                detail="Image content does not match its filename extension.",
            )
        payload = DetectionRequest(
            model_id=model_id,
            image_path=str(image_path),
            confidence=confidence,
            iou=iou,
            image_size=image_size,
        )
        return await get_service(request).predict(payload, image_roots=(upload_dir,))
    finally:
        image_path.unlink(missing_ok=True)
        await file.close()

