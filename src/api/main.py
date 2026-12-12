"""FastAPI application factory and ASGI entry point.

Run with ``uvicorn src.api.main:app --host 127.0.0.1 --port 8000``.
"""

from __future__ import annotations

import logging
import asyncio
import importlib.util
import platform
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.config import APISettings
from src.api.routes import (
    analytics,
    dataset,
    detection,
    experiments,
    generation,
    models,
    training,
)
from src.api.services import APIService, APIServiceError

logger = logging.getLogger(__name__)


def create_app(
    settings: APISettings | None = None,
    *,
    services: APIService | None = None,
) -> FastAPI:
    """Create the API without requiring a dataset or loading model weights."""
    app_settings = settings or APISettings.from_env()
    app_services = services or APIService(app_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info(
            "Wildlife API started with profile=%s; model and dataset loading is lazy.",
            app_settings.profile,
        )
        yield
        app_services.shutdown()

    application = FastAPI(
        title="Project_AI_2 Wildlife Research API",
        description=(
            "Manage dataset reports, asynchronous image generation/training jobs, "
            "wildlife detection, models, experiments, and analytics. "
            "Dataset and checkpoint paths are restricted to configured storage roots."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    application.state.settings = app_settings
    application.state.services = app_services
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(app_settings.cors_origins),
        allow_credentials="*" not in app_settings.cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @application.exception_handler(APIServiceError)
    async def api_service_error_handler(
        _request: Request,
        error: APIServiceError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=error.status_code,
            content={"detail": str(error)},
        )

    @application.exception_handler(RequestValidationError)
    async def request_validation_error_handler(
        _request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        details = [
            {
                "type": item.get("type", "validation_error"),
                "loc": item.get("loc", ()),
                "msg": item.get("msg", "Invalid request."),
            }
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    @application.get("/api/health", tags=["system"])
    async def health() -> dict[str, Any]:
        return {"status": "ok", "profile": app_settings.profile}

    @application.get("/api/system-info", tags=["system"])
    async def system_info() -> dict[str, Any]:
        def inspect_runtime() -> dict[str, Any]:
            result: dict[str, Any] = {
                "python": platform.python_version(),
                "profile": app_settings.profile,
                "torch_available": importlib.util.find_spec("torch") is not None,
                "cuda_available": False,
                "gpu_names": [],
            }
            if not result["torch_available"]:
                return result
            try:
                import torch

                result["torch_version"] = torch.__version__
                result["cuda_available"] = torch.cuda.is_available()
                if result["cuda_available"]:
                    result["gpu_names"] = [
                        torch.cuda.get_device_name(index)
                        for index in range(torch.cuda.device_count())
                    ]
            except (ImportError, OSError, RuntimeError) as error:
                result["torch_error"] = str(error)
            return result

        return await asyncio.to_thread(inspect_runtime)

    for api_router in (
        dataset.router,
        generation.router,
        detection.router,
        models.router,
        training.router,
        experiments.router,
        analytics.router,
    ):
        application.include_router(api_router)
    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
