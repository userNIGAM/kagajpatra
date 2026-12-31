"""Text-only translation and model status endpoints.

The PDF endpoint is the primary product surface.  These routes are useful for
manual model checks and for future clients that already have text.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException

from app.schemas.translation_schema import (
    TextTranslationRequest,
    TextTranslationResponse,
    TranslationModelStatus,
    VerificationModelStatus,
)
from app.services.translation_service import (
    ModelLoadError,
    get_translation_service,
)
from app.services.verification_service import get_verification_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/translation", tags=["Translation"])


@router.get("/status", response_model=TranslationModelStatus)
async def translation_status() -> TranslationModelStatus:
    """Report the configured model and whether it is loaded.

    This never starts a download or model load, so the frontend can safely poll
    it while the user is choosing a file.
    """
    return TranslationModelStatus(**get_translation_service().status())


@router.post("/text", response_model=TextTranslationResponse)
async def translate_text(
    request: TextTranslationRequest,
) -> TextTranslationResponse:
    """Translate plain text without a PDF (useful for quality evaluation)."""
    service = get_translation_service()
    outcome = await asyncio.to_thread(
        service.translate_text, request.text, request.direction
    )
    return TextTranslationResponse(
        direction=request.direction,
        original_text=request.text,
        translated_text=outcome.text,
        status=outcome.status,
        model=outcome.model,
        provider=outcome.provider,
        chunk_count=outcome.chunk_count,
        failed_chunk_count=outcome.failed_chunk_count,
        warnings=outcome.warnings,
        translation_error=outcome.error,
        elapsed_seconds=outcome.elapsed_seconds,
    )


@router.post("/warmup", response_model=TranslationModelStatus)
async def warmup_model() -> TranslationModelStatus:
    """Explicitly load the model.

    The first translation normally triggers this anyway; this endpoint exists so
    a user can prepare the CPU-only model without uploading a document.
    """
    service = get_translation_service()
    try:
        await asyncio.to_thread(service.engine.ensure_loaded)
    except ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return TranslationModelStatus(**service.status())


@router.get("/verification/status", response_model=VerificationModelStatus)
async def verification_status() -> VerificationModelStatus:
    """Report optional verifier configuration without loading it."""
    return VerificationModelStatus(**get_verification_service().status())
