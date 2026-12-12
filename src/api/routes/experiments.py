"""Experiment submission, results, and comparisons."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from src.api.routes.common import get_service
from src.api.schemas import ExperimentRunRequest

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


@router.post("/run", status_code=status.HTTP_202_ACCEPTED)
async def run_experiments(
    payload: ExperimentRunRequest,
    request: Request,
) -> dict[str, Any]:
    return get_service(request).submit_experiment(payload)


@router.get("")
async def list_experiments(request: Request) -> dict[str, Any]:
    report = get_service(request).read_json_report(
        "experiments/experiment_comparison.json"
    )
    if report is None:
        return {"experiments": [], "status": "not_available"}
    return {
        "experiments": report.get("results", []),
        "status": "available",
    }


@router.get("/compare")
async def compare_experiments(request: Request) -> dict[str, Any]:
    report = get_service(request).read_json_report(
        "experiments/experiment_comparison.json"
    )
    if report is None:
        raise HTTPException(
            status_code=404,
            detail="Experiment comparison is not available; run an experiment first.",
        )
    return {
        "comparisons_vs_real_only": report.get("comparisons_vs_real_only", {}),
        "results": report.get("results", []),
    }

