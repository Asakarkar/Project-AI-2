"""Asynchronous model-training start and status endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from src.api.routes.common import get_job, get_service
from src.api.schemas import TrainingStartRequest

router = APIRouter(prefix="/api/training", tags=["training"])


@router.post("/start", status_code=status.HTTP_202_ACCEPTED)
async def start_training(
    payload: TrainingStartRequest,
    request: Request,
) -> dict[str, Any]:
    return get_service(request).submit_training(payload)


@router.get("/status")
async def training_status(
    request: Request,
    job_id: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    service = get_service(request)
    if job_id:
        job = get_job(service, job_id)
        if not str(job.get("kind", "")).startswith("training_"):
            raise HTTPException(status_code=404, detail=f"Training job was not found: {job_id}")
        return job
    if limit < 1 or limit > 1000:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 1000.")
    jobs = [
        job
        for job in service.jobs.list(limit=limit)
        if str(job.get("kind", "")).startswith("training_")
    ]
    return {"jobs": jobs}


@router.get("/jobs/{job_id}/logs")
async def training_job_logs(job_id: str, request: Request) -> dict[str, Any]:
    service = get_service(request)
    job = get_job(service, job_id)
    if not str(job.get("kind", "")).startswith("training_"):
        raise HTTPException(status_code=404, detail=f"Training job was not found: {job_id}")
    return service.read_job_log(job_id)

