"""Model catalog and metrics endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from src.api.routes.common import get_service

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("")
async def list_models(request: Request) -> dict[str, Any]:
    return {"models": get_service(request).models.list_models()}


@router.get("/{model_id}/metrics")
async def model_metrics(model_id: str, request: Request) -> dict[str, Any]:
    service = get_service(request)
    service.resolve_model(model_id)
    try:
        return service.models.metrics(model_id)
    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

