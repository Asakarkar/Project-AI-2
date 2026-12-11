"""Dataset statistics, species, and distribution endpoints."""

from __future__ import annotations

import mimetypes
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from src.api.routes.common import get_service

router = APIRouter(prefix="/api/dataset", tags=["dataset"])


@router.get("/statistics")
async def dataset_statistics(request: Request) -> dict[str, Any]:
    summary = get_service(request).read_json_report("dataset_summary.json")
    if summary is None:
        raise HTTPException(
            status_code=404,
            detail="Dataset summary is not available; inspect and analyze a dataset first.",
        )
    return summary


@router.get("/species")
async def dataset_species(request: Request) -> dict[str, Any]:
    rows = get_service(request).read_csv_report("species_distribution.csv")
    if rows is None:
        raise HTTPException(
            status_code=404,
            detail="Species distribution is not available; analyze a dataset first.",
        )
    return {"species": rows}


@router.get("/distribution")
async def dataset_distribution(request: Request) -> dict[str, Any]:
    summary = get_service(request).read_json_report("dataset_summary.json")
    if summary is None:
        raise HTTPException(
            status_code=404,
            detail="Dataset distribution is not available; analyze a dataset first.",
        )
    return {
        "images_by_species": summary.get("images_by_species", {}),
        "images_by_domain": summary.get("images_by_domain", {}),
        "images_by_split": summary.get("images_by_split", {}),
        "image_resolution_distribution": summary.get(
            "image_resolution_distribution", {}
        ),
        "file_size_distribution": summary.get("file_size_distribution", {}),
    }


@router.get("/images")
async def dataset_images(
    request: Request,
    species: str | None = None,
    domain: str | None = None,
    split: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=24, ge=1, le=100),
) -> dict[str, Any]:
    return get_service(request).list_dataset_images(
        species=species,
        domain=domain,
        split=split,
        page=page,
        page_size=page_size,
    )


@router.get("/images/preview")
async def dataset_image_preview(
    request: Request,
    image_path: str = Query(min_length=1),
) -> FileResponse:
    service = get_service(request)
    path = service.resolve_image(image_path)
    media_type, _encoding = mimetypes.guess_type(path.name)
    return FileResponse(path, media_type=media_type or "application/octet-stream")


@router.get("/annotations")
async def dataset_annotation(
    request: Request,
    annotation_path: str = Query(min_length=1),
) -> dict[str, Any]:
    return get_service(request).read_annotation(annotation_path)

