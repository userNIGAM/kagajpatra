"""Minimal OpenAI-compatible discovery endpoints.

Kajagpatra's translation API remains the primary interface.  This route exists
for clients and health probes that discover available models using the common
OpenAI ``GET /v1/models`` contract; it does not turn the PDF service into a
general chat-completions server.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.schemas.openai_schema import OpenAIModel, OpenAIModelList
from app.services.translation_service import get_translation_service

router = APIRouter(prefix="/v1", tags=["OpenAI compatibility"])


@router.get("/models", response_model=OpenAIModelList)
async def list_models() -> OpenAIModelList:
    """List the configured local translation model when it can run."""
    status = get_translation_service().status()
    model_id = str(status.get("model") or "").strip()
    dependencies_available = bool(status.get("dependencies_available"))
    if not model_id or not dependencies_available:
        return OpenAIModelList(data=[])

    provider = str(status.get("provider") or "local").strip() or "local"
    return OpenAIModelList(
        data=[
            OpenAIModel(
                id=model_id,
                owned_by=provider,
                root=model_id,
            )
        ]
    )
