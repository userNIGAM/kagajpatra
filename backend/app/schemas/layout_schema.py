"""Pydantic schemas for layout analysis and background translation jobs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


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
    confidence: float = Field(default=1.0, ge=0, le=1)
    source_bbox_px: tuple[float, float, float, float] | None = None


class LineSchema(BaseModel):
    bbox: tuple[float, float, float, float]
    text: str
    spans: list[SpanSchema] = Field(default_factory=list)


class SignatureRegionSchema(BaseModel):
    id: str
    page_number: int = Field(..., ge=1)
    bbox: tuple[float, float, float, float]
    confidence: float = Field(..., ge=0, le=1)
    source: str
    status: str = "candidate"
    reason: str = ""
    replacement: str = "[signature]"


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
    initial_translation: str | None = None
    verification: dict | None = None
    translation_status: str = "pending"
    translation_error: str | None = None
    direction: tuple[float, float] | None = None
    spans: list[SpanSchema] = Field(default_factory=list)
    lines: list[LineSchema] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    detected_language: str = "unknown"
    content_kind: str = "text"
    classification_confidence: float = Field(default=0.0, ge=0, le=1)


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
    ocr_low_confidence_words: int = Field(default=0, ge=0)
    ocr_invalid_bbox_words: int = Field(default=0, ge=0)
    ocr_clipped_bbox_words: int = Field(default=0, ge=0)
    ocr_effective_dpi: float | None = Field(default=None, ge=0)
    ocr_preprocessing: list[str] = Field(default_factory=list)
    ocr_rotation_correction: int = 0
    ocr_detected_language: str | None = None
    signature_regions: list[SignatureRegionSchema] = Field(default_factory=list)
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
    nepali_elements_detected: int = Field(default=0, ge=0)
    english_elements_detected: int = Field(default=0, ge=0)
    ocr_generated_elements: int = Field(default=0, ge=0)
    digital_pages: int = Field(..., ge=0)
    scanned_pages: int = Field(..., ge=0)
    mixed_pages: int = Field(..., ge=0)
    empty_pages: int = Field(..., ge=0)
    ocr_pages: int = Field(..., ge=0)
    mean_ocr_confidence: float | None = None
    ocr_low_confidence_words: int = Field(default=0, ge=0)
    ocr_low_resolution_pages: int = Field(default=0, ge=0)
    ocr_invalid_bbox_words: int = Field(default=0, ge=0)
    ocr_clipped_bbox_words: int = Field(default=0, ge=0)
    signature_candidates: int = Field(default=0, ge=0)
    signature_candidates_uncertain: int = Field(default=0, ge=0)
    ambiguous_language_elements: int = Field(default=0, ge=0)
    source_language: str | None = None
    target_language: str | None = None
    warnings: list[str] = Field(default_factory=list)


class JobTranslationReviewItem(BaseModel):
    page_number: int = Field(..., ge=1)
    element_id: str
    source_text: str
    translated_text: str
    machine_translation: str | None = None
    bbox: tuple[float, float, float, float] = (0, 0, 0, 0)
    review_status: Literal["pending", "accepted", "corrected"] = "pending"
    initial_translation: str | None = None
    verified_translation: str | None = None
    verification_status: Literal[
        "passed", "corrected", "needs_review", "failed"
    ] | None = None
    verification_issues: list[str] = Field(default_factory=list)
    verification_confidence: float | None = Field(default=None, ge=0, le=1)
    correction_reason: str | None = None
    proposed_translation: str | None = None
    verification_failure_code: str | None = None


class JobTranslationCorrection(BaseModel):
    translated_text: str = Field(..., min_length=1, max_length=20000)

    @field_validator("translated_text")
    @classmethod
    def require_nonempty_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("A corrected translation cannot be empty.")
        return value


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
    # ``required`` is retained for persisted jobs created before review became
    # optional; new jobs use ``available``.
    review_status: Literal[
        "not_required", "available", "required", "reviewed"
    ] = "not_required"
    review_items: list["JobTranslationReviewItem"] = Field(default_factory=list)
    verification_status: str = "disabled"
    verification_provider: str | None = None
    verification_model: str | None = None
    verification_total: int = Field(default=0, ge=0)
    verification_passed: int = Field(default=0, ge=0)
    verification_corrected: int = Field(default=0, ge=0)
    verification_needs_review: int = Field(default=0, ge=0)
    verification_failed: int = Field(default=0, ge=0)
    verification_review_required: bool = False
    verification_items: list[dict] = Field(default_factory=list)


class JobPDFBoundingBoxComparison(BaseModel):
    page_number: int = Field(..., ge=1)
    element_id: str
    original_bbox: tuple[float, float, float, float]
    translated_bbox: tuple[float, float, float, float]
    anchor_shift_pt: float = Field(..., ge=0)


class JobPDFValidationSummary(BaseModel):
    readable: bool = False
    content_checked: bool = False
    status: Literal["passed", "warning", "critical"] = "passed"
    original_page_count: int = Field(default=0, ge=0)
    page_count: int = Field(default=0, ge=0)
    page_count_preserved: bool = False
    original_text_elements: int = Field(default=0, ge=0)
    output_text_blocks: int = Field(default=0, ge=0)
    translated_text_elements_expected: int = Field(default=0, ge=0)
    translated_text_elements_found: int = Field(default=0, ge=0)
    translated_text_elements_missing: int = Field(default=0, ge=0)
    translated_text_elements_not_changed: int = Field(default=0, ge=0)
    translation_not_applied: int = Field(default=0, ge=0)
    unchanged_translations: int = Field(default=0, ge=0)
    ambiguous_language_preserved: int = Field(default=0, ge=0)
    skipped_translations: int = Field(default=0, ge=0)
    original_text_remaining: int = Field(default=0, ge=0)
    target_english_chars: int = Field(default=0, ge=0)
    bbox_elements_measured: int = Field(default=0, ge=0)
    bbox_comparisons_truncated: bool = False
    bbox_comparisons: list[JobPDFBoundingBoxComparison] = Field(
        default_factory=list
    )
    mean_bbox_anchor_shift_pt: float | None = Field(default=None, ge=0)
    max_bbox_anchor_shift_pt: float | None = Field(default=None, ge=0)
    critical_values_checked: int = Field(default=0, ge=0)
    critical_values_missing: int = Field(default=0, ge=0)
    numeric_mismatch_pages: int = Field(default=0, ge=0)
    font_size_reductions: int = Field(default=0, ge=0)
    elements_expanded: int = Field(default=0, ge=0)
    elements_truncated: int = Field(default=0, ge=0)
    overlap_count: int = Field(default=0, ge=0)
    text_overflow_elements: int = Field(default=0, ge=0)
    images_before: int = Field(default=0, ge=0)
    images_after: int = Field(default=0, ge=0)
    drawings_before: int = Field(default=0, ge=0)
    drawings_after: int = Field(default=0, ge=0)
    signature_candidates: int = Field(default=0, ge=0)
    signature_candidates_uncertain: int = Field(default=0, ge=0)
    signature_replacements_expected: int = Field(default=0, ge=0)
    signature_replacements_found: int = Field(default=0, ge=0)
    issue_counts: dict[str, int] = Field(default_factory=dict)
    issues: list["JobPDFValidationIssue"] = Field(default_factory=list)
    pages: list["JobPDFPageValidationSummary"] = Field(default_factory=list)


class JobPDFValidationIssue(BaseModel):
    severity: Literal["critical", "warning", "informational"]
    code: str
    message: str
    page_number: int | None = Field(default=None, ge=1)
    element_id: str | None = None


class JobProcessingReport(BaseModel):
    report_version: int = 1
    filename: str
    page_count: int = Field(default=0, ge=0)
    extracted_text_elements: int = Field(default=0, ge=0)
    nepali_elements_detected: int = Field(default=0, ge=0)
    english_elements_detected: int = Field(default=0, ge=0)
    english_elements_preserved: int = Field(default=0, ge=0)
    ambiguous_language_elements: int = Field(default=0, ge=0)
    translated_elements: int = Field(default=0, ge=0)
    ocr_generated_elements: int = Field(default=0, ge=0)
    signature_replacements: int = Field(default=0, ge=0)
    uncertain_signature_detections: int = Field(default=0, ge=0)
    failed_translations: int = Field(default=0, ge=0)
    skipped_translations: int = Field(default=0, ge=0)
    empty_translations: int = Field(default=0, ge=0)
    validation_status: Literal["pending", "passed", "warning", "critical"] = "pending"
    validation_warnings: list[JobPDFValidationIssue] = Field(default_factory=list)
    critical_errors: list[JobPDFValidationIssue] = Field(default_factory=list)
    output_pdf_generated: bool = False
    output_pdf_downloadable: bool = False
    output_pdf_size_bytes: int = Field(default=0, ge=0)
    processing_error: str | None = None
    processing_duration_seconds: float = Field(default=0.0, ge=0)
    peak_memory_bytes: int | None = Field(default=None, ge=0)
    peak_memory_status: Literal["not_measured"] = "not_measured"


class JobPDFPageValidationSummary(BaseModel):
    page_number: int = Field(..., ge=1)
    original_width: float | None = Field(default=None, ge=0)
    original_height: float | None = Field(default=None, ge=0)
    translated_width: float | None = Field(default=None, ge=0)
    translated_height: float | None = Field(default=None, ge=0)
    original_rotation: int | None = None
    translated_rotation: int | None = None
    original_text_elements: int = Field(default=0, ge=0)
    output_text_blocks: int = Field(default=0, ge=0)
    translated_text_elements_expected: int = Field(default=0, ge=0)
    translated_text_elements_found: int = Field(default=0, ge=0)
    translated_text_elements_missing: int = Field(default=0, ge=0)
    translated_text_elements_not_changed: int = Field(default=0, ge=0)
    bbox_elements_measured: int = Field(default=0, ge=0)
    mean_bbox_anchor_shift_pt: float | None = Field(default=None, ge=0)
    max_bbox_anchor_shift_pt: float | None = Field(default=None, ge=0)
    table_like_elements: int = Field(default=0, ge=0)
    images_before: int = Field(default=0, ge=0)
    images_after: int = Field(default=0, ge=0)
    drawings_before: int = Field(default=0, ge=0)
    drawings_after: int = Field(default=0, ge=0)
    signature_candidates: int = Field(default=0, ge=0)
    signature_uncertain: int = Field(default=0, ge=0)
    signature_replacements_expected: int = Field(default=0, ge=0)
    signature_replacements_found: int = Field(default=0, ge=0)
    font_size_reductions: int = Field(default=0, ge=0)
    elements_expanded: int = Field(default=0, ge=0)
    elements_truncated: int = Field(default=0, ge=0)
    overlap_count: int = Field(default=0, ge=0)
    text_overflow_elements: int = Field(default=0, ge=0)


class JobReconstructionSummary(BaseModel):
    page_count: int = Field(default=0, ge=0)
    elements_inserted: int = Field(default=0, ge=0)
    elements_skipped: int = Field(default=0, ge=0)
    elements_expanded: int = Field(default=0, ge=0)
    elements_font_reduced: int = Field(default=0, ge=0)
    elements_spacing_adjusted: int = Field(default=0, ge=0)
    elements_shifted: int = Field(default=0, ge=0)
    elements_truncated: int = Field(default=0, ge=0)
    signatures_replaced: int = Field(default=0, ge=0)
    overlaps: int = Field(default=0, ge=0)
    output_size: int = Field(default=0, ge=0)
    images_before: int = Field(default=0, ge=0)
    images_after: int = Field(default=0, ge=0)
    drawings_before: int = Field(default=0, ge=0)
    drawings_after: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0)
    safety_decisions: dict[str, Any] = Field(default_factory=dict)
    validation: JobPDFValidationSummary | None = None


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
    ocr_low_confidence_words: int = Field(default=0, ge=0)
    ocr_invalid_bbox_words: int = Field(default=0, ge=0)
    ocr_clipped_bbox_words: int = Field(default=0, ge=0)
    ocr_effective_dpi: float | None = Field(default=None, ge=0)
    ocr_preprocessing: list[str] = Field(default_factory=list)
    ocr_rotation_correction: int = 0
    ocr_detected_language: str | None = None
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
        "queued", "analyzing", "translating", "verifying", "reconstructing", "completed",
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
    report: JobProcessingReport
    translation_status: Literal[
        "pending", "processing", "completed", "failed"
    ] = "pending"
    review_status: Literal[
        "not_required", "available", "required", "completed", "reviewed"
    ] = "not_required"
    validation_status: Literal[
        "pending", "passed", "warning", "critical"
    ] = "pending"
    pages: list[JobPageSummary] = Field(default_factory=list)
    original_text: str = ""
    translated_text: str = ""
    preview_available: bool = False
    translated_preview_available: bool = False
    download_available: bool = False
    layout_available: bool = False
    preview_url: str | None = None
    original_preview_url: str | None = None
    translated_preview_url: str | None = None
    download_url: str | None = None
    layout_url: str | None = None
