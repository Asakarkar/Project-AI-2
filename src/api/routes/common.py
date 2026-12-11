"""Shared API dependency and job lookup helpers."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException, Request

from src.api.services import APIService


def get_service(request: Request) -> APIService:
    return request.app.state.services


def get_job(service: APIService, job_id: str) -> dict[str, Any]:
    try:
        return service.jobs.get(job_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

