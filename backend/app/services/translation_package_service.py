"""Export/import translation packages for NLLB-independent workflows."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from app.schemas.translation_package_schema import (
    PACKAGE_SCHEMA_VERSION,
    TranslationImportEntry,
    TranslationPackageDocument,
    TranslationPackageElement,
    TranslationPackageExport,
    TranslationPackageImport,
    TranslationPackagePage,
)

_PROTECTED_VALUE_RE = re.compile(
    r"(\d[\d,./:-]*|\b[A-Z]{1,4}\d[\w-]*\b|https?://\S+|www\.\S+|\S+@\S+)"
)
_WHITESPACE_RE = re.compile(r"\s+")


def compute_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text or "").strip()
    return _WHITESPACE_RE.sub(" ", normalized)


def _protected_flags(text: str) -> list[str]:
    flags: list[str] = []
    if _PROTECTED_VALUE_RE.search(text or ""):
        flags.append("contains_protected_value")
    if re.search(r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b", text or ""):
        flags.append("date_like")
    if re.search(r"\b\d{6,}\b", (text or "").replace(",", "")):
        flags.append("long_identifier")
    if re.search(r"[A-Za-z]", text or "") and re.search(r"[\u0900-\u097F]", text or ""):
        flags.append("mixed_script")
    return flags


def _requires_translation(element: Any, direction: str) -> bool:
    text = (getattr(element, "content", "") or "").strip()
    if not text:
        return False
    kind = getattr(element, "content_kind", "text")
    lang = getattr(element, "detected_language", "unknown")
    notes = " ".join(getattr(element, "notes", []) or [])
    if "Preserved ambiguous Devanagari" in notes:
        return False
    if "signature" in kind.lower() or "signature" in str(getattr(element, "type", "")).lower():
        return False
    if kind in {"number", "identifier", "punctuation"}:
        return False
    if direction == "ne_to_en":
        if lang in {"nepali", "mixed"}:
            return True
        if lang == "ambiguous" and re.search(r"[\u0900-\u097F]", text):
            # ambiguous Devanagari is review-required, not auto-required translation
            return False
        return False
    # en_to_ne
    if lang in {"english", "mixed"}:
        return True
    return False


def _review_flags(element: Any) -> list[str]:
    flags: list[str] = []
    notes = list(getattr(element, "notes", []) or [])
    text = getattr(element, "content", "") or ""
    lang = getattr(element, "detected_language", "unknown")
    conf = float(getattr(element, "confidence", 1.0) or 0.0)
    if lang == "ambiguous":
        flags.append("ambiguous_language")
    if conf < 0.6:
        flags.append("low_confidence")
    if any("OCR" in note or "ocr" in note.lower() for note in notes):
        flags.append("ocr_note")
    if _protected_flags(text):
        flags.append("protected_value_review")
    if getattr(element, "source", "") == "ocr" and conf < 0.75:
        flags.append("ocr_review_recommended")
    return flags


def build_translation_package(
    *,
    layout: Any,
    original_pdf_bytes: bytes,
    filename: str,
    direction: str,
) -> dict:
    doc = TranslationPackageDocument(
        document_id=layout.document_id,
        source_sha256=compute_sha256(original_pdf_bytes),
        filename=filename,
        page_count=layout.total_pages,
        created_at=datetime.now(timezone.utc).isoformat(),
        package_schema_version=PACKAGE_SCHEMA_VERSION,
        translation_direction=direction,  # type: ignore[arg-type]
    )
    pages = [
        TranslationPackagePage(
            page_number=page.page_number,
            width=page.width,
            height=page.height,
            rotation=page.rotation,
            page_type=page.page_type,
        )
        for page in layout.pages
    ]
    elements: list[TranslationPackageElement] = []
    reading_order = 0
    for page in layout.pages:
        for element in page.elements:
            reading_order += 1
            text = element.content or ""
            elements.append(
                TranslationPackageElement(
                    element_id=element.id,
                    page_number=element.page_number,
                    original_source_text=text,
                    normalized_source_text=normalize_text(text),
                    bbox=tuple(float(v) for v in element.bbox),
                    source=element.source,  # type: ignore[arg-type]
                    language_classification=getattr(element, "detected_language", "unknown"),
                    element_type=getattr(element, "type", "text"),
                    reading_order=reading_order,
                    paragraph_group_id=f"p{element.page_number}-b{element.block_number}" if element.block_number is not None else None,
                    table_cell=None,
                    font={
                        "name": element.font.name,
                        "size": element.font.size,
                        "bold": element.font.bold,
                        "italic": element.font.italic,
                        "color": element.font.color,
                    },
                    ocr_confidence=float(element.confidence) if getattr(element, "source", "") == "ocr" else None,
                    protected_value_flags=_protected_flags(text),
                    signature_graphic_classification="signature_region" if "signature" in " ".join(getattr(element, "notes", [])).lower() else None,
                    review_flags=_review_flags(element),
                    translation_status=getattr(element, "translation_status", "pending"),
                    requires_translation=_requires_translation(element, direction),
                    approved_translation=None,
                    status_reason=None,
                )
            )

    payload = TranslationPackageExport(document=doc, pages=pages, elements=elements)
    return payload.model_dump()


def validate_import_package(
    *,
    package: dict,
    layout: Any,
    original_pdf_bytes: bytes,
    expected_direction: str,
) -> tuple[TranslationPackageImport, list[dict], dict[str, TranslationImportEntry], list[str]]:
    try:
        parsed = TranslationPackageImport.model_validate(package)
    except Exception as exc:
        raise ValueError(f"Malformed translation package: {exc}") from exc

    errors: list[dict] = []
    warnings: list[str] = []
    if parsed.document.package_schema_version != PACKAGE_SCHEMA_VERSION:
        errors.append(_issue("critical", "package_version_mismatch", "Unsupported package schema version.", None, None))
    if parsed.document.document_id != layout.document_id:
        errors.append(_issue("critical", "document_id_mismatch", "Package document_id does not match the job layout.", None, None))
    actual_checksum = compute_sha256(original_pdf_bytes)
    if parsed.document.source_sha256 != actual_checksum:
        errors.append(_issue("critical", "source_checksum_mismatch", "Package source_sha256 does not match the original PDF.", None, None))
    if parsed.document.translation_direction != expected_direction:
        errors.append(_issue("critical", "direction_mismatch", "Package translation direction does not match the job direction.", None, None))

    source_elements = {element.id: element for element in layout.iter_elements()}
    seen: set[str] = set()
    duplicates: list[str] = []
    unknown: list[str] = []
    entry_by_id: dict[str, TranslationImportEntry] = {}
    for entry in parsed.elements:
        if entry.element_id in seen:
            duplicates.append(entry.element_id)
            errors.append(_issue("critical", "duplicate_element_id", f"Duplicate import entry for element {entry.element_id}.", None, entry.element_id))
            continue
        seen.add(entry.element_id)
        if entry.element_id not in source_elements:
            unknown.append(entry.element_id)
            errors.append(_issue("critical", "unknown_element_id", f"Unknown element_id {entry.element_id}.", None, entry.element_id))
            continue
        entry_by_id[entry.element_id] = entry

    # completeness checks
    for element in layout.iter_elements():
        entry = entry_by_id.get(element.id)
        if entry is None:
            # missing entry: allow only if element is not translatable and we preserve by default? no, be explicit.
            if _requires_translation(element, expected_direction):
                errors.append(_issue("critical", "missing_translation", f"Missing required translation for element {element.id}.", element.page_number, element.id))
            else:
                warnings.append(f"Element {element.id} has no import entry; it will be preserved explicitly as unchanged.")
            continue
        if entry.status == "translated":
            text = (entry.translated_text or "").strip()
            if not text:
                errors.append(_issue("critical", "invalid_translation", f"Translated element {element.id} has empty translated_text.", element.page_number, element.id))
            # do not allow identical destructive nonsense; but identical can be valid for names; keep as warning only when requires translation.
            if _requires_translation(element, expected_direction) and normalize_text(text) == normalize_text(element.content or ""):
                warnings.append(f"Element {element.id} is marked translated but text is unchanged.")
        elif entry.status == "preserved":
            pass
        elif entry.status == "excluded":
            if not (entry.reason or "").strip():
                errors.append(_issue("critical", "missing_exclusion_reason", f"Excluded element {element.id} is missing a reason.", element.page_number, element.id))
        elif entry.status in {"review_required", "failed"}:
            errors.append(_issue("critical", "unresolved_element", f"Element {element.id} is marked {entry.status}.", element.page_number, element.id))

    report = {
        "status": "ok" if not errors else "invalid",
        "document_id": parsed.document.document_id,
        "source_sha256": parsed.document.source_sha256,
        "expected_source_sha256": actual_checksum,
        "total_elements": len(source_elements),
        "import_entries": len(parsed.elements),
        "duplicate_element_ids": duplicates,
        "unknown_element_ids": unknown,
        "missing_element_ids": [e.id for e in layout.iter_elements() if e.id not in entry_by_id],
        "errors": errors,
        "warnings": warnings,
    }
    return parsed, errors, entry_by_id, warnings


def _issue(severity: str, code: str, message: str, page_number: int | None, element_id: str | None) -> dict:
    return {
        "severity": severity,
        "code": code,
        "message": message,
        "page_number": page_number,
        "element_id": element_id,
    }


def apply_import_to_layout(*, layout: Any, entry_by_id: dict[str, TranslationImportEntry], direction: str) -> dict:
    """Apply imported decisions to layout elements in-memory. Never mutates source content."""
    counts = Counter()
    for element in layout.iter_elements():
        entry = entry_by_id.get(element.id)
        original = element.content or ""
        if entry is None:
            # explicit default preserve for non-required elements; required ones were already errors
            element.translated_text = original
            element.translation_status = "skipped"
            element.translation_error = None
            element.notes = list(getattr(element, "notes", []) or []) + ["Preserved: no import entry provided."]
            counts["preserved"] += 1
            continue
        if entry.status == "translated":
            element.translated_text = entry.translated_text
            element.translation_status = "success"
            element.translation_error = None
            element.notes = list(getattr(element, "notes", []) or []) + ["Applied approved external translation."]
            counts["translated"] += 1
        elif entry.status == "preserved":
            element.translated_text = original
            element.translation_status = "skipped"
            element.translation_error = None
            reason = (entry.reason or "").strip()
            note = "Preserved by external review."
            if reason:
                note += f" Reason: {reason}"
            element.notes = list(getattr(element, "notes", []) or []) + [note]
            counts["preserved"] += 1
        elif entry.status == "excluded":
            element.translated_text = original
            element.translation_status = "skipped"
            element.translation_error = None
            reason = (entry.reason or "").strip()
            element.notes = list(getattr(element, "notes", []) or []) + [f"Excluded by external review. Reason: {reason}"]
            counts["excluded"] += 1
        elif entry.status in {"review_required", "failed"}:
            element.translated_text = original
            element.translation_status = "failed"
            element.translation_error = entry.reason or entry.status
            counts[entry.status] += 1
    layout.direction = direction
    layout.metadata = dict(getattr(layout, "metadata", {}) or {})
    layout.metadata["translation_import"] = {
        "applied_at": datetime.now(timezone.utc).isoformat(),
        "counts": dict(counts),
    }
    return dict(counts)
