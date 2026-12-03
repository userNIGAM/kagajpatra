"""Pydantic schemas for layout analysis and background translation jobs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class FontSchema(BaseModel):
    name: str = ""
    size: float = Field(default=0.0, ge=0)
    color: int = 0
    flags: int = 0
    bold: bool = False
    italic: bool = False
    serif: bool = False
    mono: bool = False
    ascender: float | None = None
    descender: float | None = None


class SpanSchema(BaseModel):
    text: str
    bbox: tuple[float, float, float, float]
    origin: tuple[float, float] | None = None
    font: FontSchema
    direction: tuple[float, float] | None = None


class LineSchema(BaseModel):
    bbox: tuple[float, float, float, float]
    text: str
    spans: list[SpanSchema] = Field(default_factory=list)


class LayoutElementSchema(BaseModel):
    id: str
    page_number: int = Field(..., ge=1)
    type: str
    content: str
    bbox: tuple[float, float, float, float]
    source: str
    font: FontSchema
    confidence: float = Field(default=0.0, ge=0, le=1)
    alignment: str = "left"
    block_number: int | None = None
    line_number: int | None = None
    translated_text: str | None = None
    translation_status: str = "pending"
    translation_error: str | None = None
    direction: tuple[float, float] | None = None
    spans: list[SpanSchema] = Field(default_factory=list)
    lines: list[LineSchema] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class LayoutPageSchema(BaseModel):
    page_number: int = Field(..., ge=1)
    width: float = Field(..., ge=0)
    height: float = Field(..., ge=0)
    rotation: int = 0
    page_type: str
    source: str
    elements: list[LayoutElementSchema] = Field(default_factory=list)
    digital_char_count: int = Field(default=0, ge=0)
    text_area_ratio: float = Field(default=0.0, ge=0)
    image_area_ratio: float = Field(default=0.0, ge=0)
    image_count: int = Field(default=0, ge=0)
    drawing_count: int = Field(default=0, ge=0)
    ocr_used: bool = False
    ocr_confidence: float | None = None
    ocr_languages: str | None = None
    warnings: list[str] = Field(default_factory=list)


class DocumentLayoutSchema(BaseModel):
    document_id: str
    filename: str
    total_pages: int = Field(..., ge=0)
    pages: list[LayoutPageSchema] = Field(default_factory=list)
    source_language: str | None = None
    target_language: str | None = None
    direction: str | None = None
    coordinate_space: str = "unrotated_pdf_points"
    created_at: str
    text_elements: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


class LayoutAnalysisResponse(DocumentLayoutSchema):
    """Response returned by the synchronous layout analysis endpoint."""


class JobAnalysisSummary(BaseModel):
    total_pages: int = Field(..., ge=0)
    text_elements: int = Field(..., ge=0)
    digital_pages: int = Field(..., ge=0)
    scanned_pages: int = Field(..., ge=0)
    mixed_pages: int = Field(..., ge=0)
    empty_pages: int = Field(..., ge=0)
    ocr_pages: int = Field(..., ge=0)
    mean_ocr_confidence: float | None = None
    source_language: str | None = None
    target_language: str | None = None
    warnings: list[str] = Field(default_factory=list)


class JobTranslationSummary(BaseModel):
    status: str | None = None
    total: int = Field(default=0, ge=0)
    translated: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    empty: int = Field(default=0, ge=0)
    model: str | None = None
    provider: str | None = None
    elapsed_seconds: float = Field(default=0.0, ge=0)
    translation_error: str | None = None


class JobReconstructionSummary(BaseModel):
    page_count: int = Field(default=0, ge=0)
    elements_inserted: int = Field(default=0, ge=0)
    elements_skipped: int = Field(default=0, ge=0)
    elements_expanded: int = Field(default=0, ge=0)
    elements_font_reduced: int = Field(default=0, ge=0)
    elements_spacing_adjusted: int = Field(default=0, ge=0)
    elements_shifted: int = Field(default=0, ge=0)
    elements_truncated: int = Field(default=0, ge=0)
    overlaps: int = Field(default=0, ge=0)
    output_size: int = Field(default=0, ge=0)
    images_before: int = Field(default=0, ge=0)
    images_after: int = Field(default=0, ge=0)
    drawings_before: int = Field(default=0, ge=0)
    drawings_after: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0)


class JobPageSummary(BaseModel):
    page_number: int = Field(..., ge=1)
    page_type: str
    source: str
    width: float = Field(..., ge=0)
    height: float = Field(..., ge=0)
    rotation: int = 0
    ocr_used: bool = False
    ocr_confidence: float | None = None
    ocr_languages: str | None = None
    element_count: int = Field(default=0, ge=0)
    translated_elements: int = Field(default=0, ge=0)
    failed_elements: int = Field(default=0, ge=0)
    skipped_elements: int = Field(default=0, ge=0)
    original_text: str = ""
    translated_text: str = ""
    warnings: list[str] = Field(default_factory=list)


class JobStatusResponse(BaseModel):
    job_id: str
    filename: str
    direction: Literal["ne_to_en", "en_to_ne"]
    status: Literal[
        "queued", "analyzing", "translating", "reconstructing", "completed",
        "failed", "cancelled",
    ]
    stage: str
    message: str
    progress: float = Field(..., ge=0, le=100)
    pages_processed: int = Field(default=0, ge=0)
    total_pages: int = Field(default=0, ge=0)
    created_at: str
    updated_at: str
    elapsed_seconds: float = Field(default=0.0, ge=0)
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    analysis: JobAnalysisSummary | None = None
    translation: JobTranslationSummary | None = None
    reconstruction: JobReconstructionSummary | None = None
    pages: list[JobPageSummary] = Field(default_factory=list)
    original_text: str = ""
    translated_text: str = ""
    preview_available: bool = False
    download_available: bool = False
    layout_available: bool = False
    preview_url: str | None = None
    original_preview_url: str | None = None
    translated_preview_url: str | None = None
    download_url: str | None = None
    layout_url: str | None = None
