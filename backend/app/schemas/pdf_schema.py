"""Pydantic schemas for PDF text extraction."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PDFPageText(BaseModel):
    page_number: int = Field(..., ge=1)
    text: str
    requires_ocr: bool
    char_count: int = Field(..., ge=0)
    extraction_error: str | None = None


class PDFExtractResponse(BaseModel):
    filename: str
    total_pages: int = Field(..., ge=0)
    extracted_text: str
    pages: list[PDFPageText]
    pages_with_text: int = Field(..., ge=0)
    pages_requiring_ocr: int = Field(..., ge=0)
    status: Literal["success", "partial", "no_selectable_text"]
    warnings: list[str] = Field(default_factory=list)
