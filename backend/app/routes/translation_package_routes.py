from __future__ import annotations

import asyncio

from fastapi import APIRouter, Body, HTTPException, Path
from fastapi.responses import JSONResponse

from app.routes.pdf_routes import _JOB_ID_PATTERN, _raise_http_for_job_error
from app.services import job_service
from app.services.translation_import_service import (
    export_translation_package,
    import_translation_package,
    reconstruct_imported_job,
)

router = APIRouter(prefix="/api/pdf", tags=["PDF"])


@router.get("/jobs/{job_id}/translation-package")
async def export_job_translation_package(job_id: str = Path(..., pattern=_JOB_ID_PATTERN)):
    """Export a stable, checksum-bound translation package for external translation."""
    try:
        payload = await asyncio.to_thread(export_translation_package, job_service.get_job_manager(), job_id)
    except job_service.JobError as exc:
        _raise_http_for_job_error(exc)
        raise
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})


@router.post("/jobs/{job_id}/translation-import")
async def import_job_translation_package(
    job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
    package: dict = Body(...),
):
    """Validate and apply an externally translated package to a job layout."""
    try:
        report = await asyncio.to_thread(import_translation_package, job_service.get_job_manager(), job_id, package)
    except job_service.JobError as exc:
        _raise_http_for_job_error(exc)
        raise
    status_code = 200 if report.get("status") in {"applied", "valid"} else 422
    return JSONResponse(content=report, status_code=status_code)


@router.post("/jobs/{job_id}/reconstruct-imported")
async def reconstruct_imported_translation(
    job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
):
    """Reconstruct PDF from already-imported external translations without NLLB/Gemini."""
    try:
        report = await asyncio.to_thread(reconstruct_imported_job, job_service.get_job_manager(), job_id)
    except job_service.JobError as exc:
        _raise_http_for_job_error(exc)
        raise
    status_code = 200 if report.get("status") == "completed" else 422
    return JSONResponse(content=report, status_code=status_code)
