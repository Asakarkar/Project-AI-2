"""Research overview and measured performance artifacts."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Request

from src.api.routes.common import get_service

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/overview")
async def analytics_overview(request: Request) -> dict[str, Any]:
    service = get_service(request)
    jobs = service.jobs.list(limit=1000)
    return {
        "profile": service.settings.profile,
        "dataset": service.read_json_report("dataset_summary.json"),
        "model_count": len(service.models.list_models()),
        "jobs": {
            "active": sum(job.get("status") in {"queued", "running"} for job in jobs),
            "completed": sum(job.get("status") == "completed" for job in jobs),
            "failed": sum(job.get("status") == "failed" for job in jobs),
            "interrupted": sum(job.get("status") == "interrupted" for job in jobs),
        },
        "experiments_available": (
            service.read_json_report("experiments/experiment_comparison.json")
            is not None
        ),
    }


@router.get("/performance")
async def analytics_performance(request: Request) -> dict[str, Any]:
    service = get_service(request)
    return {
        "baseline": service.read_json_report("baseline_metrics.json"),
        "experiments": service.read_json_report(
            "experiments/experiment_comparison.json"
        ),
        "synthetic_quality": service.read_json_report(
            "synthetic_quality_report.json"
        ),
        "note": (
            "Values are read from completed evaluation reports. Missing metrics are "
            "not estimated or replaced with synthetic values."
        ),
    }


@router.get("/curves")
async def analytics_curves(request: Request) -> dict[str, Any]:
    return await asyncio.to_thread(get_service(request).read_training_curves)

