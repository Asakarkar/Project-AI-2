"""Asynchronous synthetic image-generation endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, status

from src.api.routes.common import get_job, get_service
from src.api.schemas import GenerationRequest

router = APIRouter(prefix="/api/generation", tags=["generation"])


@router.get("/statistics")
async def generation_statistics(request: Request) -> dict[str, Any]:
    return get_service(request).generation_statistics()


@router.get("/images")
async def generation_images(
    request: Request,
    species: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=24, ge=1, le=100),
) -> dict[str, Any]:
    return get_service(request).list_generation_images(
        species=species,
        page=page,
        page_size=page_size,
    )


@router.post("/generate", status_code=status.HTTP_202_ACCEPTED)
async def generate_images(
    payload: GenerationRequest,
    request: Request,
) -> dict[str, Any]:
    return get_service(request).submit_generation(payload)


@router.get("/jobs")
async def list_generation_jobs(
    request: Request,
    limit: int = 100,
) -> dict[str, Any]:
    if limit < 1 or limit > 1000:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 1000.")
    jobs = get_service(request).jobs.list(kind="generation", limit=limit)
    return {"jobs": jobs}


@router.get("/jobs/{job_id}")
async def get_generation_job(job_id: str, request: Request) -> dict[str, Any]:
    job = get_job(get_service(request), job_id)
    if job.get("kind") != "generation":
        raise HTTPException(status_code=404, detail=f"Generation job was not found: {job_id}")
    return job

