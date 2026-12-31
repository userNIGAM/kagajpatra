"""Kachuwa FastAPI application.

Run from the ``backend`` directory with:

    uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routes.pdf_routes import router as pdf_router
from app.routes.translation_routes import router as translation_router
from app.routes.openai_routes import router as openai_router
from app.routes.translation_package_routes import router as translation_package_router

logger = logging.getLogger(__name__)


def _warmup_in_background() -> None:
    from app.services.translation_service import get_translation_service

    try:
        get_translation_service().engine.ensure_loaded()
    except Exception as exc:  # pragma: no cover - startup convenience only
        logger.warning("Background model warmup failed: %s", exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info(
        "Kachuwa API starting (provider=%s, model=%s, device=%s)",
        settings.translation_provider,
        settings.translation_model,
        settings.translation_device,
    )
    if settings.translation_warmup_on_startup:
        threading.Thread(
            target=_warmup_in_background,
            name="kachuwa-model-warmup",
            daemon=True,
        ).start()
    yield


app = FastAPI(
    title="Kachuwa API",
    description="PDF-only Nepali <-> English translation engine",
    version="1.0.0",
    lifespan=lifespan,
)

_settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(pdf_router)
app.include_router(translation_router)
app.include_router(openai_router)
app.include_router(translation_package_router)


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok",
        "service": "kachuwa",
        "pdf_only": True,
        "max_pdf_mb": get_settings().max_pdf_mb,
    }


@app.get("/health")
async def health_compatibility() -> dict:
    """Compatibility alias for deployments that probe the conventional path."""
    return await health()


@app.get("/")
async def root() -> dict:
    return {
        "name": "Kachuwa API",
        "docs": "/docs",
        "health": "/api/health",
        "endpoints": [
            "POST /api/pdf/extract",
            "POST /api/pdf/translate",
            "POST /api/pdf/analyze",
            "POST /api/pdf/jobs",
            "GET /api/pdf/jobs/{job_id}",
            "GET /api/pdf/jobs/{job_id}/layout",
            "GET /api/pdf/jobs/{job_id}/preview?page=1&source=auto",
            "GET /api/pdf/jobs/{job_id}/download",
            "POST /api/translation/text",
            "GET /api/translation/status",
            "GET /api/translation/verification/status",
            "GET /api/pdf/jobs/{job_id}/translation-package",
            "POST /api/pdf/jobs/{job_id}/translation-import",
            "POST /api/pdf/jobs/{job_id}/reconstruct-imported",
            "GET /v1/models",
        ],
    }
