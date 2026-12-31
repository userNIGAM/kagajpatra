"""PDF extraction, layout analysis and translation HTTP endpoints."""

from __future__ import annotations

import asyncio
import logging
from typing import Literal
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, Path, Query, UploadFile
from fastapi.responses import Response

from app.config import get_settings
from app.schemas.layout_schema import (
    DocumentLayoutSchema,
    JobTranslationCorrection,
    JobStatusResponse,
    LayoutAnalysisResponse,
)
from app.schemas.pdf_schema import PDFExtractResponse, PDFPageText
from app.schemas.translation_schema import PDFPageTranslation, PDFTranslateResponse
from app.services import job_service, layout_service, pdf_extractor
from app.services.pdf_extractor import (
    EncryptedPDFError,
    InvalidPDFError,
    PDFExtractionError,
    PDFTooLargeError,
)
from app.services.translation_service import (
    BatchTranslation,
    InvalidDirectionError,
    get_translation_service,
    parse_direction,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/pdf", tags=["PDF"])

_READ_CHUNK_SIZE = 1024 * 1024
_JOB_ID_PATTERN = r"^[0-9a-f]{32}$"



async def _read_upload_limited(file: UploadFile) -> bytes:
    """Read an upload without ever exceeding the configured size limit."""
    settings = get_settings()
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_READ_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > settings.max_pdf_bytes:
            raise PDFTooLargeError(
                f"File too large. Maximum allowed size is "
                f"{settings.max_pdf_mb:.0f} MB."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _raise_http_for_pdf_error(exc: PDFExtractionError) -> None:
    if isinstance(exc, PDFTooLargeError):
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    if isinstance(exc, EncryptedPDFError):
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if isinstance(exc, InvalidPDFError):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise HTTPException(status_code=422, detail=str(exc)) from exc


def _extract_response(document: pdf_extractor.ExtractedDocument) -> PDFExtractResponse:
    if document.pages_with_text == 0:
        status = "no_selectable_text"
    elif document.pages_requiring_ocr > 0:
        status = "partial"
    else:
        status = "success"

    return PDFExtractResponse(
        filename=document.filename,
        total_pages=document.total_pages,
        extracted_text=document.extracted_text,
        pages=[
            PDFPageText(
                page_number=page.page_number,
                text=page.text,
                requires_ocr=page.requires_ocr,
                char_count=page.char_count,
                extraction_error=page.extraction_error,
            )
            for page in document.pages
        ],
        pages_with_text=document.pages_with_text,
        pages_requiring_ocr=document.pages_requiring_ocr,
        status=status,
        warnings=document.warnings,
    )


@router.post("/extract", response_model=PDFExtractResponse)
async def extract_pdf(file: UploadFile = File(...)) -> PDFExtractResponse:
    """Extract selectable text page by page. The original PDF is not stored."""
    try:
        content = await _read_upload_limited(file)
        document = pdf_extractor.extract_pdf(content, file.filename)
    except PDFExtractionError as exc:
        _raise_http_for_pdf_error(exc)
        raise  # pragma: no cover - _raise_http_for_pdf_error always raises
    finally:
        await file.close()

    return _extract_response(document)


def _translate_response(
    document: pdf_extractor.ExtractedDocument,
    direction: str,
    batch: BatchTranslation,
) -> PDFTranslateResponse:
    warnings: list[str] = []
    for warning in [*document.warnings, *batch.warnings]:
        if warning not in warnings:
            warnings.append(warning)

    return PDFTranslateResponse(
        filename=document.filename,
        direction=direction,  # type: ignore[arg-type]
        total_pages=document.total_pages,
        original_text=document.extracted_text,
        translated_text=batch.translated_text,
        pages=[
            PDFPageTranslation(
                page_number=page.page_number,
                original_text=page.original_text,
                translated_text=page.translated_text,
                requires_ocr=page.requires_ocr,
                translation_status=page.status,
                error=page.error,
                chunk_count=page.chunk_count,
                translated_chunk_count=page.translated_chunk_count,
            )
            for page in batch.pages
        ],
        translation_status=batch.status,
        model=batch.model,
        provider=batch.provider,
        pages_translated=batch.pages_translated,
        pages_failed=batch.pages_failed,
        pages_requiring_ocr=batch.pages_requiring_ocr,
        untranslated_pages=batch.untranslated_pages,
        warnings=warnings,
        translation_error=batch.translation_error,
        elapsed_seconds=batch.elapsed_seconds,
    )


@router.post("/translate", response_model=PDFTranslateResponse)
async def translate_pdf(
    file: UploadFile = File(...),
    direction: str = Form(...),
) -> PDFTranslateResponse:
    """Extract a PDF and translate it with the configured local model.

    The original text is always returned, even when model loading or generation
    fails.  Failures are reported per page and in ``translation_status``.
    """
    try:
        parsed_direction = parse_direction(direction)
    except InvalidDirectionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        content = await _read_upload_limited(file)
        document = pdf_extractor.extract_pdf(content, file.filename)
    except PDFExtractionError as exc:
        _raise_http_for_pdf_error(exc)
        raise  # pragma: no cover
    finally:
        await file.close()

    service = get_translation_service()
    # CPU inference is blocking; run it in a worker thread so the API can still
    # answer health/status requests while a document is being translated.
    batch = await asyncio.to_thread(service.translate_pages, document.pages, parsed_direction)
    return _translate_response(document, parsed_direction, batch)


# ----------------------------------------------------------------------
# Layout analysis
# ----------------------------------------------------------------------


def _layout_response(layout: layout_service.DocumentLayout) -> LayoutAnalysisResponse:
    payload = layout.to_dict()
    payload["text_elements"] = layout.text_element_count
    return LayoutAnalysisResponse.model_validate(payload)


@router.post("/analyze", response_model=LayoutAnalysisResponse)
async def analyze_pdf_layout(
    file: UploadFile = File(...),
    direction: str | None = Form(None),
    enable_ocr: bool = Form(True),
) -> LayoutAnalysisResponse:
    """Classify every page and return a unified digital/OCR layout.

    No translation or reconstruction happens here.  This endpoint is useful
    for inspecting OCR confidence, element boxes and page classification
    before starting a full translation job.
    """
    parsed_direction: str | None = None
    if direction is not None and direction.strip():
        try:
            parsed_direction = parse_direction(direction)
        except InvalidDirectionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        content = await _read_upload_limited(file)
        layout = await asyncio.to_thread(
            layout_service.analyze_pdf,
            content,
            file.filename,
            parsed_direction,
            get_settings(),
            None,
            enable_ocr,
        )
    except PDFExtractionError as exc:
        _raise_http_for_pdf_error(exc)
        raise  # pragma: no cover
    finally:
        await file.close()
    return _layout_response(layout)


# ----------------------------------------------------------------------
# Background translation jobs
# ----------------------------------------------------------------------


def _raise_http_for_job_error(exc: job_service.JobError) -> None:
    if isinstance(exc, job_service.JobNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, job_service.JobNotReadyError):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if isinstance(exc, job_service.JobTimeoutError):
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    raise HTTPException(status_code=500, detail=str(exc)) from exc


def _content_disposition(filename: str) -> str:
    ascii_name = filename.encode("ascii", "ignore").decode("ascii")
    ascii_name = (ascii_name or "document.pdf").replace('"', "")
    return (
        f'attachment; filename="{ascii_name}"; '
        f"filename*=UTF-8''{quote(filename)}"
    )


@router.post(
    "/jobs",
    response_model=JobStatusResponse,
    status_code=202,
    summary="Start a layout-preserving translation job",
)
async def create_translation_job(
    file: UploadFile = File(...),
    direction: str = Form(...),
) -> JobStatusResponse:
    """Upload a PDF and start analysis, translation and reconstruction.

    The response is returned immediately with a job id.  Poll
    ``GET /api/pdf/jobs/{job_id}`` for real phase progress, extracted and
    translated text, warnings, and download URLs.
    """
    try:
        parsed_direction = parse_direction(direction)
    except InvalidDirectionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        content = await _read_upload_limited(file)
        status = await asyncio.to_thread(
            job_service.get_job_manager().create_job,
            content,
            file.filename,
            parsed_direction,
        )
    except PDFExtractionError as exc:
        _raise_http_for_pdf_error(exc)
        raise  # pragma: no cover
    except job_service.JobError as exc:
        _raise_http_for_job_error(exc)
        raise  # pragma: no cover
    finally:
        await file.close()
    return JobStatusResponse.model_validate(status)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_translation_job(
    job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
    include_text: bool = Query(True),
) -> JobStatusResponse:
    """Return real progress, results, warnings and output URLs for a job."""
    try:
        status = job_service.get_job_manager().get_status(job_id, include_text)
    except job_service.JobError as exc:
        _raise_http_for_job_error(exc)
        raise  # pragma: no cover
    return JobStatusResponse.model_validate(status)


@router.get("/jobs/{job_id}/layout", response_model=DocumentLayoutSchema)
async def get_translation_job_layout(
    job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
) -> DocumentLayoutSchema:
    """Download the normalized layout JSON (original + translated text)."""
    try:
        payload = job_service.get_job_manager().get_layout(job_id)
    except job_service.JobError as exc:
        _raise_http_for_job_error(exc)
        raise  # pragma: no cover
    payload.setdefault(
        "text_elements",
        sum(len(page.get("elements", [])) for page in payload.get("pages", [])),
    )
    return DocumentLayoutSchema.model_validate(payload)


@router.post("/jobs/{job_id}/review", response_model=JobStatusResponse)
async def review_translation_job(
    job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
) -> JobStatusResponse:
    """Optionally record review and rebuild after user edits."""
    try:
        status = await asyncio.to_thread(
            job_service.get_job_manager().mark_translation_reviewed,
            job_id,
        )
    except job_service.JobError as exc:
        _raise_http_for_job_error(exc)
        raise  # pragma: no cover
    return JobStatusResponse.model_validate(status)


@router.post(
    "/jobs/{job_id}/review/items/{element_id}/accept",
    response_model=JobStatusResponse,
)
async def accept_translation_review_item(
    job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
    element_id: str = Path(..., min_length=1, max_length=80),
) -> JobStatusResponse:
    """Mark one unchanged machine translation as accepted."""
    try:
        status = await asyncio.to_thread(
            job_service.get_job_manager().update_translation_review_item,
            job_id,
            element_id,
        )
    except job_service.JobError as exc:
        _raise_http_for_job_error(exc)
        raise  # pragma: no cover
    return JobStatusResponse.model_validate(status)


@router.put(
    "/jobs/{job_id}/review/items/{element_id}",
    response_model=JobStatusResponse,
)
async def correct_translation_review_item(
    correction: JobTranslationCorrection,
    job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
    element_id: str = Path(..., min_length=1, max_length=80),
) -> JobStatusResponse:
    """Save a human correction and rebuild/revalidate the PDF."""
    try:
        status = await asyncio.to_thread(
            job_service.get_job_manager().update_translation_review_item,
            job_id,
            element_id,
            translated_text=correction.translated_text,
        )
    except job_service.JobError as exc:
        _raise_http_for_job_error(exc)
        raise  # pragma: no cover
    return JobStatusResponse.model_validate(status)


@router.get("/jobs/{job_id}/preview")
async def get_translation_job_preview(
    job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
    page: int = Query(1, ge=1),
    source: Literal["auto", "original", "translated"] = Query("auto"),
) -> Response:
    """Render one page of the original or reconstructed PDF as a PNG preview."""
    try:
        image = await asyncio.to_thread(
            job_service.get_job_manager().render_preview,
            job_id,
            page,
            source,
        )
    except job_service.JobError as exc:
        _raise_http_for_job_error(exc)
        raise  # pragma: no cover
    return Response(
        content=image,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/jobs/{job_id}/download")
async def download_translated_pdf(
    job_id: str = Path(..., pattern=_JOB_ID_PATTERN),
) -> Response:
    """Download the reconstructed PDF with translated text in place."""
    try:
        content, filename = await asyncio.to_thread(
            job_service.get_job_manager().get_pdf_bytes,
            job_id,
            "translated",
        )
    except job_service.JobError as exc:
        _raise_http_for_job_error(exc)
        raise  # pragma: no cover
    return Response(
        content=content,
        media_type="application/pdf",
        headers={
            "Content-Disposition": _content_disposition(filename),
            "Cache-Control": "no-store",
        },
    )
