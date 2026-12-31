"""Schemas for external translation package export/import."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


PACKAGE_SCHEMA_VERSION = "1.0"


class TranslationPackageDocument(BaseModel):
    document_id: str
    source_sha256: str
    filename: str
    page_count: int = Field(..., ge=0)
    created_at: str
    package_schema_version: str = PACKAGE_SCHEMA_VERSION
    translation_direction: Literal["ne_to_en", "en_to_ne"]


class TranslationPackagePage(BaseModel):
    page_number: int = Field(..., ge=1)
    width: float = Field(..., ge=0)
    height: float = Field(..., ge=0)
    rotation: int = 0
    page_type: Literal["digital", "scanned", "mixed", "empty"]


class TranslationPackageElement(BaseModel):
    element_id: str
    page_number: int = Field(..., ge=1)
    original_source_text: str
    normalized_source_text: str = ""
    bbox: tuple[float, float, float, float]
    source: Literal["digital", "ocr"]
    language_classification: str = "unknown"
    element_type: str = "text"
    reading_order: int = Field(..., ge=0)
    paragraph_group_id: str | None = None
    table_cell: dict[str, Any] | None = None
    font: dict[str, Any] = Field(default_factory=dict)
    ocr_confidence: float | None = Field(default=None, ge=0, le=1)
    protected_value_flags: list[str] = Field(default_factory=list)
    signature_graphic_classification: str | None = None
    review_flags: list[str] = Field(default_factory=list)
    translation_status: str = "pending"
    requires_translation: bool = False
    approved_translation: str | None = None
    status_reason: str | None = None


class TranslationPackageExport(BaseModel):
    document: TranslationPackageDocument
    pages: list[TranslationPackagePage]
    elements: list[TranslationPackageElement]


class TranslationImportEntry(BaseModel):
    element_id: str
    status: Literal["translated", "preserved", "excluded", "review_required", "failed"]
    translated_text: str | None = None
    reason: str | None = None
    reviewer: str | None = None

    @model_validator(mode="after")
    def validate_entry(self) -> "TranslationImportEntry":
        if self.status == "translated":
            if self.translated_text is None or not str(self.translated_text).strip():
                raise ValueError("translated entries must include non-empty translated_text")
        if self.status == "excluded" and not (self.reason or "").strip():
            raise ValueError("excluded entries must include a reason")
        if self.status == "preserved" and self.reason is None:
            # allow empty reason but keep explicit; normalize to empty string
            self.reason = ""
        if self.status in {"review_required", "failed"} and not (self.reason or "").strip():
            raise ValueError(f"{self.status} entries must include a reason")
        return self


class TranslationPackageImport(BaseModel):
    document: TranslationPackageDocument
    elements: list[TranslationImportEntry]

    @field_validator("elements")
    @classmethod
    def non_empty_elements(cls, value: list[TranslationImportEntry]) -> list[TranslationImportEntry]:
        if not value:
            raise ValueError("elements must not be empty")
        return value
