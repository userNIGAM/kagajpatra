"""Pydantic schemas for translation endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PDFPageTranslation(BaseModel):
    page_number: int = Field(..., ge=1)
    original_text: str
    translated_text: str
    requires_ocr: bool
    translation_status: Literal["success", "failed", "empty", "ocr_required"]
    error: str | None = None
    chunk_count: int = Field(default=0, ge=0)
    translated_chunk_count: int = Field(default=0, ge=0)


class PDFTranslateResponse(BaseModel):
    filename: str
    direction: Literal["ne_to_en", "en_to_ne"]
    total_pages: int = Field(..., ge=0)
    original_text: str
    translated_text: str
    pages: list[PDFPageTranslation]
    translation_status: Literal["success", "partial", "failed", "no_text"]
    model: str
    provider: str
    pages_translated: int = Field(..., ge=0)
    pages_failed: int = Field(..., ge=0)
    pages_requiring_ocr: int = Field(..., ge=0)
    untranslated_pages: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    translation_error: str | None = None
    elapsed_seconds: float = Field(..., ge=0)


class TextTranslationRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500_000)
    direction: Literal["ne_to_en", "en_to_ne"]


class TextTranslationResponse(BaseModel):
    direction: Literal["ne_to_en", "en_to_ne"]
    original_text: str
    translated_text: str
    status: Literal["success", "failed", "empty"]
    model: str
    provider: str
    chunk_count: int = Field(..., ge=0)
    failed_chunk_count: int = Field(..., ge=0)
    warnings: list[str] = Field(default_factory=list)
    translation_error: str | None = None
    elapsed_seconds: float = Field(..., ge=0)


class TranslationModelStatus(BaseModel):
    provider: str
    model: str
    loaded: bool
    device: str
    torch_dtype: str
    quantization: str
    dependencies_available: bool
    directions: list[str]
    max_input_tokens: int
    max_new_tokens: int
    num_beams: int
    detail: str


class VerificationModelStatus(BaseModel):
    enabled: bool
    provider: str
    model: str | None = None
    loaded: bool = False
    configured: bool = False
    detail: str
