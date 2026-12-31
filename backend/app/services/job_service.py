"""Background jobs for layout-preserving PDF translation.

A job owns one upload and runs the three pipeline phases in a daemon thread:

1. layout analysis (digital text + Tesseract OCR for scanned pages),
2. element-level translation (the original text is never overwritten),
3. reconstruction (original PDF as background, translated text in place).

The original upload, the reconstructed PDF, the layout JSON and a small
metadata file are kept together under ``settings.output_dir/<job_id>``.  API
responses only expose the opaque job id and relative endpoint URLs, never
filesystem paths.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import threading
import time
import unicodedata
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

from app.config import Settings, get_settings
from app.services import layout_service, reconstruction_service
from app.services.verification_service import get_verification_service

# Imported directly on purpose: tests replace this symbol with a fake engine.
from app.services.translation_service import (
    extract_critical_literals,
    get_translation_service,
    parse_direction,
)
from app.services.pdf_extractor import (
    EncryptedPDFError,
    InvalidPDFError,
    PDFExtractionError,
    safe_filename,
    validate_pdf_upload,
)

logger = logging.getLogger(__name__)

_JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_TERMINAL_STATES = {"completed", "failed", "cancelled"}
_ACTIVE_STATES = {"queued", "analyzing", "translating", "reconstructing"}
_MAX_WARNINGS = 250
_MAX_BBOX_COMPARISONS = 250
_PDF_NUMERIC_VALUE_RE = re.compile(
    r"(?<![A-Za-z0-9_])[0-9०-९][0-9०-९,]*(?:\.[0-9०-९]+)?%?"
    r"(?![A-Za-z0-9_])"
)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_DEVANAGARI_TO_ASCII = str.maketrans(
    "\u0966\u0967\u0968\u0969\u096a\u096b\u096c\u096d\u096e\u096f",
    "0123456789",
)
_PDF_DASHES = str.maketrans(
    {
        0x2010: "-",
        0x2011: "-",
        0x2012: "-",
        0x2013: "-",
        0x2014: "-",
        0x2015: "-",
    }
)

# Progress shares for the three pipeline phases (percent of total).
_ANALYSIS_START = 2.0
_ANALYSIS_END = 30.0
_TRANSLATION_END = 75.0
_VERIFICATION_END = 82.0
_RECONSTRUCTION_END = 100.0


class JobError(Exception):
    """Base class for job errors."""

    code = "job_error"


class JobNotFoundError(JobError):
    code = "job_not_found"


class JobNotReadyError(JobError):
    code = "job_not_ready"


class JobTimeoutError(JobError):
    code = "job_timeout"


@dataclass
class JobRecord:
    id: str
    filename: str
    direction: str
    status: str = "queued"
    stage: str = "queued"
    message: str = "Queued for processing."
    progress: float = 0.0
    pages_processed: int = 0
    total_pages: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    analysis: dict | None = None
    translation: dict | None = None
    reconstruction: dict | None = None
    pages: list[dict] = field(default_factory=list)
    original_text: str = ""
    translated_text: str = ""
    download_available: bool = False
    translated_preview_available: bool = False
    layout_available: bool = False
    cancelled: bool = False
    timeout_deadline: float | None = None
    layout: object | None = field(default=None, repr=False)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def elapsed_seconds(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.time()
        return max(0.0, end - self.created_at)

    def processing_report(self) -> dict:
        analysis = self.analysis or {}
        translation = self.translation or {}
        reconstruction = self.reconstruction or {}
        validation = reconstruction.get("validation") or {}
        validation_issues = validation.get("issues") or []
        elements = [
            element
            for page in getattr(self.layout, "pages", [])
            for element in page.elements
        ]
        english_preserved = sum(
            1
            for element in elements
            if getattr(element, "detected_language", "") == "english"
            and getattr(element, "translation_status", "pending")
            in {"success", "skipped", "failed"}
            and getattr(element, "translated_text", None) == element.content
        )
        if self.layout is not None:
            outcome_counts = _element_outcome_counts(elements)
        else:
            outcome_counts = {
                "translated": int(translation.get("translated", 0) or 0),
                "skipped": int(translation.get("skipped", 0) or 0),
                "failed": int(translation.get("failed", 0) or 0),
                "empty": int(translation.get("empty", 0) or 0),
            }
        output_generated = bool(
            self.translated_preview_available or self.download_available
        )
        return {
            "report_version": 1,
            "filename": self.filename,
            "page_count": int(
                self.total_pages or analysis.get("total_pages", 0) or 0
            ),
            "extracted_text_elements": int(
                analysis.get("text_elements", 0) or 0
            ),
            "nepali_elements_detected": int(
                analysis.get("nepali_elements_detected", 0) or 0
            ),
            "english_elements_detected": int(
                analysis.get("english_elements_detected", 0) or 0
            ),
            "english_elements_preserved": english_preserved,
            "ambiguous_language_elements": int(
                analysis.get("ambiguous_language_elements", 0) or 0
            ),
            "translated_elements": outcome_counts["translated"],
            "ocr_generated_elements": int(
                analysis.get("ocr_generated_elements", 0) or 0
            ),
            "signature_replacements": int(
                reconstruction.get(
                    "signatures_replaced",
                    validation.get("signature_replacements_found", 0),
                )
                or 0
            ),
            "uncertain_signature_detections": int(
                analysis.get("signature_candidates_uncertain", 0) or 0
            ),
            "failed_translations": outcome_counts["failed"],
            "skipped_translations": outcome_counts["skipped"],
            "empty_translations": outcome_counts["empty"],
            "validation_status": validation.get("status", "pending"),
            "validation_warnings": [
                issue
                for issue in validation_issues
                if issue.get("severity") == "warning"
            ],
            "critical_errors": [
                issue
                for issue in validation_issues
                if issue.get("severity") == "critical"
            ],
            "output_pdf_generated": output_generated,
            "output_pdf_downloadable": self.download_available,
            "output_pdf_size_bytes": (
                int(reconstruction.get("output_size", 0) or 0)
                if output_generated
                else 0
            ),
            "processing_error": self.error,
            "processing_duration_seconds": round(self.elapsed_seconds(), 3),
            "peak_memory_bytes": None,
            "peak_memory_status": "not_measured",
        }

    def to_status_dict(self) -> dict:
        preview_base = f"/api/pdf/jobs/{self.id}/preview"
        has_translated = self.translated_preview_available
        translation_summary = self.translation or {}
        validation_status = (
            (self.reconstruction or {}).get("validation") or {}
        ).get("status", "pending")
        if translation_summary:
            translation_status = (
                "failed"
                if translation_summary.get("status") == "failed"
                or translation_summary.get("translation_error")
                else "completed"
            )
        elif self.status in {"translating", "reconstructing"}:
            translation_status = "processing"
        else:
            translation_status = "pending"
        nested_review_status = translation_summary.get(
            "review_status", "not_required"
        )
        review_status = (
            "completed"
            if nested_review_status == "reviewed"
            else nested_review_status
        )
        return {
            "job_id": self.id,
            "filename": self.filename,
            "direction": self.direction,
            "status": self.status,
            "stage": self.stage,
            "message": self.message,
            "progress": round(min(100.0, max(0.0, self.progress)), 1),
            "pages_processed": self.pages_processed,
            "total_pages": self.total_pages,
            "created_at": _iso(self.created_at),
            "updated_at": _iso(self.updated_at),
            "elapsed_seconds": round(self.elapsed_seconds(), 3),
            "error": self.error,
            "warnings": list(self.warnings),
            "analysis": self.analysis,
            "translation": self.translation,
            "reconstruction": self.reconstruction,
            "report": self.processing_report(),
            "translation_status": translation_status,
            "review_status": review_status,
            "validation_status": validation_status,
            "pages": list(self.pages),
            "original_text": self.original_text,
            "translated_text": self.translated_text,
            "preview_available": True,
            "translated_preview_available": self.translated_preview_available,
            "download_available": self.download_available,
            "layout_available": self.layout_available,
            "preview_url": preview_base,
            "original_preview_url": f"{preview_base}?source=original",
            "translated_preview_url": (
                f"{preview_base}?source=translated"
                if has_translated
                else None
            ),
            "download_url": (
                f"/api/pdf/jobs/{self.id}/download"
                if self.download_available
                else None
            ),
            "layout_url": (
                f"/api/pdf/jobs/{self.id}/layout"
                if self.layout_available
                else None
            ),
        }


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _dedupe(items: list[str], limit: int = _MAX_WARNINGS) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        text = (item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        output.append(text)
        if len(output) >= limit:
            output.append("Additional warnings were omitted.")
            break
    return output


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _validate_pdf_structure(content: bytes) -> None:
    """Reject corrupt/encrypted/empty PDFs before a job is accepted."""
    try:
        document = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise InvalidPDFError(
            "Could not open the PDF. The file may be corrupt or have an "
            "unsupported structure."
        ) from exc
    try:
        if document.needs_pass:
            raise EncryptedPDFError(
                "This PDF is password-protected. Please remove the password "
                "and upload it again."
            )
        if document.page_count <= 0:
            raise InvalidPDFError("The PDF does not contain any pages.")
    finally:
        document.close()


def _compact_content(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        char
        for char in normalized
        if unicodedata.category(char)[0] in {"L", "M", "N"}
    )


def _numeric_value_counts(text: str) -> Counter[str]:
    text = text.translate(_PDF_DASHES)
    for values in extract_critical_literals(text).values():
        for value in values:
            text = text.replace(value, " ")
    values = (
        match.group()
        .translate(_DEVANAGARI_TO_ASCII)
        .replace(",", "")
        for match in _PDF_NUMERIC_VALUE_RE.finditer(text)
    )
    return Counter(values)


def _text_block_records(page: pymupdf.Page) -> list[tuple[str, pymupdf.Rect]]:
    records: list[tuple[str, pymupdf.Rect]] = []
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except Exception:  # pragma: no cover - malformed text layer
        return records
    for block in blocks:
        if block.get("type") != 0:
            continue
        lines = [
            " ".join(
                span.get("text", "")
                for span in line.get("spans", [])
                if span.get("text", "").strip()
            )
            for line in block.get("lines", [])
        ]
        text = " ".join(line for line in lines if line).strip()
        if text:
            records.append(
                (text, pymupdf.Rect(block.get("bbox", (0, 0, 0, 0))))
            )
    return records


def _text_span_records(page: pymupdf.Page) -> list[tuple[str, pymupdf.Rect]]:
    records: list[tuple[str, pymupdf.Rect]] = []
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except Exception:  # pragma: no cover - malformed text layer
        return records
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span.get("text", "").strip()
                if text:
                    records.append(
                        (text, pymupdf.Rect(span.get("bbox", (0, 0, 0, 0))))
                    )
    return records


def _translation_text_boxes(
    expected: str,
    spans: list[tuple[str, pymupdf.Rect]],
    blocks: list[tuple[str, pymupdf.Rect]],
    source_bbox: pymupdf.Rect,
    alignment: str,
) -> list[pymupdf.Rect]:
    """Match wrapped output text to its own span sequence before broad blocks."""
    if not expected:
        return []

    exact_spans = [
        bbox for text, bbox in spans if expected == _compact_content(text)
    ]

    if alignment == "center":
        source_x = (source_bbox.x0 + source_bbox.x1) / 2.0
        x_anchor = lambda rect: (rect.x0 + rect.x1) / 2.0
    elif alignment == "right":
        source_x = source_bbox.x1
        x_anchor = lambda rect: rect.x1
    else:
        source_x = source_bbox.x0
        x_anchor = lambda rect: rect.x0
    x_tolerance = max(30.0, min(80.0, source_bbox.width * 0.3))
    column_spans = [
        record
        for record in spans
        if abs(x_anchor(record[1]) - source_x) <= x_tolerance
    ]
    ordered_spans = sorted(
        column_spans, key=lambda record: (record[1].y0, record[1].x0)
    )
    grouped: list[pymupdf.Rect] = []
    for start in range(len(ordered_spans)):
        text_parts: list[str] = []
        box: pymupdf.Rect | None = None
        for end in range(start, min(len(ordered_spans), start + 32)):
            text_parts.append(_compact_content(ordered_spans[end][0]))
            box = (
                pymupdf.Rect(ordered_spans[end][1])
                if box is None
                else box | ordered_spans[end][1]
            )
            combined = "".join(text_parts)
            if combined == expected and box is not None:
                grouped.append(pymupdf.Rect(box))
                break
            if len(combined) > len(expected):
                break
    # Keep both exact and wrapped candidates.  A translated string can occur
    # more than once on a page, and a writer can split one logical string into
    # several spans.  Returning exact spans immediately made the first
    # duplicate consume the occurrence belonging to a later element.
    candidates = [*exact_spans, *grouped]

    exact_blocks = [
        bbox for text, bbox in blocks if expected == _compact_content(text)
    ]
    candidates.extend(exact_blocks)
    if candidates:
        return candidates
    if len(expected) < 12:
        return []
    containing_spans = [
        bbox for text, bbox in spans if expected in _compact_content(text)
    ]
    candidates.extend(containing_spans)
    if candidates:
        return candidates
    # Last resort: block containing the text. Avoid row-wide table blocks when a
    # narrower block exists by preferring blocks whose width is closest to the
    # source box.
    containing_blocks = [
        bbox for text, bbox in blocks if expected in _compact_content(text)
    ]
    candidates.extend(containing_blocks)
    return candidates


def _bbox_anchor(rect: pymupdf.Rect, alignment: str) -> tuple[float, float]:
    if alignment == "center":
        return (rect.x0 + rect.x1) / 2.0, rect.y0
    if alignment == "right":
        return rect.x1, rect.y0
    return rect.x0, rect.y0


def _validation_status(issues: list[dict]) -> str:
    if any(issue["severity"] == "critical" for issue in issues):
        return "critical"
    if any(issue["severity"] == "warning" for issue in issues):
        return "warning"
    return "passed"


def _can_add_validation_issue(issues: list[dict], severity: str) -> bool:
    if severity == "critical":
        return True
    noncritical_count = sum(
        issue["severity"] != "critical" for issue in issues
    )
    return noncritical_count < _MAX_WARNINGS


def _validate_reconstructed_pdf(
    original_content: bytes,
    translated_content: bytes,
    layout,
    *,
    require_translated_text: bool,
) -> tuple[dict, list[str]]:
    original = None
    try:
        original = pymupdf.open(stream=original_content, filetype="pdf")
        translated = pymupdf.open(stream=translated_content, filetype="pdf")
    except Exception as exc:
        if original is not None:
            original.close()
        raise reconstruction_service.ReconstructionOpenError(
            "The generated PDF could not be reopened for content validation."
        ) from exc

    issues: list[dict] = []
    layout_direction = getattr(layout, "direction", None)
    translated_expected = 0
    translated_found = 0
    translated_not_changed = 0
    translation_not_applied = 0
    unchanged_translations = 0
    ambiguous_preserved = 0
    skipped_preserved = 0
    original_text_remaining = 0
    target_english_chars = 0
    critical_checked = 0
    critical_missing = 0
    numeric_mismatch_pages = 0
    original_text_elements = sum(len(page.elements) for page in layout.pages)
    output_text_blocks = 0
    bbox_shifts: list[float] = []
    bbox_comparisons: list[dict] = []
    signature_candidates = 0
    signature_uncertain = 0
    signature_accepted = 0
    signature_replacements_found = 0
    page_reports: list[dict] = []
    validate_text_content = require_translated_text or (
        translated_content != original_content
    )

    def add_issue(
        severity: str,
        code: str,
        message: str,
        page_number: int | None = None,
        element_id: str | None = None,
    ) -> None:
        if not _can_add_validation_issue(issues, severity):
            return
        issues.append(
            {
                "severity": severity,
                "code": code,
                "message": message,
                "page_number": page_number,
                "element_id": element_id,
            }
        )

    try:
        if translated.needs_pass or translated.page_count <= 0:
            raise reconstruction_service.ReconstructionOpenError(
                "The generated PDF is encrypted or has no readable pages."
            )

        if translated.page_count != original.page_count:
            add_issue(
                "critical",
                "page_count_changed",
                "PDF validation: output page count differs from the original "
                f"({translated.page_count} vs {original.page_count}).",
            )

        for index, layout_page in enumerate(layout.pages):
            page_number = layout_page.page_number
            if index >= original.page_count or index >= translated.page_count:
                add_issue(
                    "critical",
                    "page_missing",
                    f"Page {page_number}: the original or reconstructed page is missing.",
                    page_number,
                )
                numeric_mismatch_pages += 1
                page_reports.append(
                    {
                        "page_number": page_number,
                        "original_text_elements": len(layout_page.elements),
                        "table_like_elements": sum(
                            any(
                                "table-like" in note.casefold()
                                for note in getattr(element, "notes", [])
                            )
                            for element in layout_page.elements
                        ),
                    }
                )
                continue

            original_page = original.load_page(index)
            translated_page = translated.load_page(index)
            source_rect = original_page.mediabox
            output_rect = translated_page.mediabox
            if (
                abs(source_rect.width - output_rect.width) > 0.1
                or abs(source_rect.height - output_rect.height) > 0.1
                or original_page.rotation != translated_page.rotation
            ):
                add_issue(
                    "critical",
                    "page_geometry_changed",
                    f"Page {page_number}: reconstructed page dimensions or "
                    "orientation differ from the original.",
                    page_number,
                )

            translated_page_text = translated_page.get_text("text")
            page_regions = list(getattr(layout_page, "signature_regions", []) or [])
            page_uncertain = sum(
                1
                for region in page_regions
                if (
                    region.get("status", "candidate")
                    if isinstance(region, dict)
                    else getattr(region, "status", "candidate")
                )
                == "uncertain"
            )
            page_accepted = len(page_regions) - page_uncertain
            page_replacements = translated_page_text.count("[signature]")
            signature_candidates += len(page_regions)
            signature_uncertain += page_uncertain
            signature_accepted += page_accepted
            signature_replacements_found += page_replacements
            if page_uncertain:
                add_issue(
                    "informational",
                    "signature_uncertain",
                    f"Page {page_number}: {page_uncertain} signature candidate(s) "
                    "were uncertain and were deliberately left unchanged.",
                    page_number,
                )
            if page_replacements < page_accepted:
                add_issue(
                    "warning",
                    "signature_replacement_missing",
                    f"Page {page_number}: {page_accepted - page_replacements} "
                    "accepted signature region(s) do not contain the "
                    "'[signature]' marker in the output.",
                    page_number,
                )
            compact_page_text = _compact_content(translated_page_text)
            output_english_chars = len(_LATIN_RE.findall(translated_page_text))
            output_blocks = _text_block_records(translated_page)
            output_spans = _text_span_records(translated_page)
            output_text_blocks += len(output_blocks)
            page_expected = 0
            page_found = 0
            page_not_changed = 0
            page_shifts: list[float] = []
            page_final_boxes: list[tuple[str, pymupdf.Rect]] = []
            used_output_boxes: set[tuple[float, float, float, float]] = set()
            for element in layout_page.elements:
                if any(
                    "Non-horizontal text orientation is unsupported" in note
                    for note in getattr(element, "notes", [])
                ):
                    add_issue(
                        "warning",
                        "unsupported_orientation",
                        f"Page {page_number}: element {element.id} was kept in "
                        "its original orientation and was not translated.",
                        page_number,
                        element.id,
                    )

            if validate_text_content:
                for element in layout_page.elements:
                    if element.translation_status not in {"success", "skipped"}:
                        continue
                    expected_text = (element.translated_text or "").strip()
                    compact_expected = _compact_content(expected_text)
                    if not compact_expected:
                        continue
                    unchanged_ocr = (
                        getattr(element, "source", "") == "ocr"
                        and compact_expected
                        == _compact_content(element.content or "")
                    )
                    if unchanged_ocr:
                        page_not_changed += 1
                        add_issue(
                            "warning",
                            "ocr_translation_unchanged",
                            f"Page {page_number}: OCR element {element.id} was "
                            "unchanged by translation and remains only in the "
                            "original page image; its translated text cannot be "
                            "verified from the PDF text layer. Review its OCR "
                            "text and confidence.",
                            page_number,
                            element.id,
                        )
                        continue

                    if element.translation_status == "skipped":
                        notes = " ".join(
                            str(note)
                            for note in (getattr(element, "notes", None) or [])
                        )
                        if "Preserved ambiguous Devanagari" in notes:
                            ambiguous_preserved += 1
                            add_issue(
                                "informational",
                                "ambiguous_language_preserved",
                                f"Page {page_number}: element {element.id} is "
                                "ambiguous Devanagari and was deliberately "
                                "preserved unchanged.",
                                page_number,
                                element.id,
                            )
                        elif "Non-horizontal text orientation" in notes:
                            # Already reported as unsupported_orientation.
                            pass
                        else:
                            skipped_preserved += 1
                            add_issue(
                                "warning",
                                "translation_skipped",
                                f"Page {page_number}: element {element.id} was "
                                "not translated; its original text was kept.",
                                page_number,
                                element.id,
                            )
                        continue

                    if layout_direction == "ne_to_en":
                        compact_source = _compact_content(element.content or "")
                        source_deva = len(
                            _DEVANAGARI_RE.findall(element.content or "")
                        )
                        if source_deva >= 4:
                            target_latin = len(_LATIN_RE.findall(expected_text))
                            target_deva = len(
                                _DEVANAGARI_RE.findall(expected_text)
                            )
                            if compact_source and compact_source == compact_expected:
                                unchanged_translations += 1
                                add_issue(
                                    "critical",
                                    "translation_unchanged",
                                    f"Page {page_number}: element {element.id} "
                                    "was not changed by the Nepali-to-English "
                                    "translation.",
                                    page_number,
                                    element.id,
                                )
                            elif target_latin == 0:
                                translation_not_applied += 1
                                add_issue(
                                    "critical",
                                    "translation_not_applied",
                                    f"Page {page_number}: element {element.id} "
                                    "should have been translated to English but "
                                    "its translated text contains no Latin "
                                    "letters.",
                                    page_number,
                                    element.id,
                                )
                            elif target_deva > source_deva * 0.5:
                                translation_not_applied += 1
                                add_issue(
                                    "critical",
                                    "translation_not_applied",
                                    f"Page {page_number}: element {element.id} "
                                    "still contains mostly Devanagari after an "
                                    "English translation was requested.",
                                    page_number,
                                    element.id,
                                )

                        if (
                            getattr(element, "source", "") != "ocr"
                            and source_deva >= 4
                            and compact_source
                            and compact_source != compact_expected
                            and len(compact_source) >= 12
                            and compact_source in compact_page_text
                        ):
                            original_text_remaining += 1
                            add_issue(
                                "critical",
                                "original_text_remaining",
                                f"Page {page_number}: the original Nepali text "
                                f"for element {element.id} is still present in "
                                "the generated PDF alongside its translation.",
                                page_number,
                                element.id,
                            )

                    translated_expected += 1
                    page_expected += 1
                    source_bbox_value = getattr(element, "bbox", None)
                    if source_bbox_value is None:
                        add_issue(
                            "critical",
                            "bbox_unmeasured",
                            f"Page {page_number}: translated text for element "
                            f"{element.id} has no source bounding box, so its "
                            "final position cannot be validated.",
                            page_number,
                            element.id,
                        )
                        continue

                    source_bbox = pymupdf.Rect(source_bbox_value)
                    alignment = getattr(element, "alignment", "left")
                    matching_boxes = _translation_text_boxes(
                        compact_expected,
                        output_spans,
                        output_blocks,
                        source_bbox,
                        alignment,
                    )
                    available_boxes = [
                        bbox
                        for bbox in matching_boxes
                        if tuple(round(float(value), 2) for value in bbox)
                        not in used_output_boxes
                    ]
                    if not available_boxes:
                        add_issue(
                            "critical",
                            "missing_translated_text",
                            f"Page {page_number}: translated text for element "
                            f"{element.id} has no unique matching occurrence and "
                            "bounding box in the generated PDF.",
                            page_number,
                            element.id,
                        )
                        continue

                    translated_found += 1
                    page_found += 1
                    source_anchor = _bbox_anchor(source_bbox, alignment)
                    output_bbox = min(
                        available_boxes,
                        key=lambda bbox: math.hypot(
                            _bbox_anchor(bbox, alignment)[0] - source_anchor[0],
                            _bbox_anchor(bbox, alignment)[1] - source_anchor[1],
                        ),
                    )
                    output_box_key = tuple(
                        round(float(value), 2) for value in output_bbox
                    )
                    used_output_boxes.add(output_box_key)
                    page_final_boxes.append((element.id, pymupdf.Rect(output_bbox)))
                    page_rect = translated_page.rect
                    if translated_page.rotation in (90, 270):
                        page_right = float(page_rect.height)
                        page_bottom = float(page_rect.width)
                    else:
                        page_right = float(page_rect.width)
                        page_bottom = float(page_rect.height)
                    if (
                        output_bbox.x0 < -0.5
                        or output_bbox.y0 < -0.5
                        or output_bbox.x1 > page_right + 0.5
                        or output_bbox.y1 > page_bottom + 0.5
                    ):
                        add_issue(
                            "critical",
                            "text_out_of_page",
                            f"Page {page_number}: final text for element "
                            f"{element.id} has bounding box "
                            f"{tuple(round(value, 2) for value in output_bbox)} "
                            "outside the visible page bounds.",
                            page_number,
                            element.id,
                        )
                    output_anchor = _bbox_anchor(output_bbox, alignment)
                    shift = math.hypot(
                        source_anchor[0] - output_anchor[0],
                        source_anchor[1] - output_anchor[1],
                    )
                    bbox_shifts.append(shift)
                    page_shifts.append(shift)
                    if len(bbox_comparisons) < _MAX_BBOX_COMPARISONS:
                        bbox_comparisons.append(
                            {
                                "page_number": page_number,
                                "element_id": element.id,
                                "original_bbox": tuple(
                                    round(value, 2) for value in source_bbox
                                ),
                                "translated_bbox": tuple(
                                    round(value, 2) for value in output_bbox
                                ),
                                "anchor_shift_pt": round(shift, 2),
                            }
                        )

                numeric_elements = [
                    element
                    for element in layout_page.elements
                    if not (
                        getattr(element, "source", "") == "ocr"
                        and _compact_content(element.translated_text or "")
                        == _compact_content(element.content or "")
                    )
                ]
                source_text = "\n".join(
                    element.content for element in numeric_elements
                )
                normalized_output = unicodedata.normalize(
                    "NFKC", translated_page_text
                ).translate(_PDF_DASHES)
                for element in numeric_elements:
                    for kind, values in extract_critical_literals(
                        element.content
                    ).items():
                        for value in values:
                            critical_checked += 1
                            if (
                                unicodedata.normalize("NFKC", value).translate(
                                    _PDF_DASHES
                                )
                                not in normalized_output
                            ):
                                critical_missing += 1
                                add_issue(
                                    "critical",
                                    "critical_value_missing",
                                    f"Page {page_number}: element {element.id} "
                                    f"is missing its original {kind[:-1]} "
                                    f"{value!r} in the generated PDF.",
                                    page_number,
                                    element.id,
                                )

                original_numeric = _numeric_value_counts(source_text)
                translated_numeric = _numeric_value_counts(translated_page_text)
                missing_numeric = original_numeric - translated_numeric
                extra_numeric = translated_numeric - original_numeric
                if missing_numeric or extra_numeric:
                    numeric_mismatch_pages += 1
                    details = []
                    if missing_numeric:
                        details.append(
                            "missing "
                            + ", ".join(sorted(missing_numeric.elements()))
                        )
                    if extra_numeric:
                        details.append(
                            "unexpected "
                            + ", ".join(sorted(extra_numeric.elements()))
                        )
                    add_issue(
                        "critical",
                        "numeric_values_changed",
                        f"Page {page_number}: numeric values differ after PDF "
                        f"reconstruction ({'; '.join(details)}).",
                        page_number,
                    )

            page_overlap_count = 0
            for first_index, (first_id, first_box) in enumerate(page_final_boxes):
                for second_id, second_box in page_final_boxes[first_index + 1 :]:
                    area = reconstruction_service._rect_intersection(
                        first_box, second_box
                    )
                    if area <= 4.0:
                        continue
                    smaller_area = min(
                        max(1.0, first_box.width * first_box.height),
                        max(1.0, second_box.width * second_box.height),
                    )
                    overlap_ratio = area / smaller_area
                    if overlap_ratio < 0.05:
                        continue
                    page_overlap_count += 1
                    add_issue(
                        "critical",
                        "final_text_overlap",
                        f"Page {page_number}: final text boxes for elements "
                        f"{first_id} {tuple(round(value, 2) for value in first_box)} "
                        f"and {second_id} "
                        f"{tuple(round(value, 2) for value in second_box)} "
                        f"overlap by {area:.1f} pt² "
                        f"({overlap_ratio * 100:.1f}% of the smaller box).",
                        page_number,
                        first_id,
                    )

            images_before = len(original_page.get_image_info())
            images_after = len(translated_page.get_image_info())
            original_drawings = original_page.get_drawings()
            drawings_before = len(original_drawings)
            drawings_after = len(translated_page.get_drawings())
            signature_rects = [
                reconstruction_service._expand_rect(
                    pymupdf.Rect(
                        region.get("bbox")
                        if isinstance(region, dict)
                        else region.bbox
                    ),
                    1.0,
                )
                for region in (getattr(layout_page, "signature_regions", None) or [])
                if (
                    region.get("status", "candidate")
                    if isinstance(region, dict)
                    else getattr(region, "status", "candidate")
                )
                != "uncertain"
            ]
            signature_drawings_removed = 0
            for drawing in original_drawings:
                drawing_rect = pymupdf.Rect(drawing.get("rect", (0, 0, 0, 0)))
                if any(
                    reconstruction_service._rect_fits_inside(drawing_rect, region)
                    for region in signature_rects
                ):
                    signature_drawings_removed += 1
            if images_after < images_before:
                add_issue(
                    "warning",
                    "images_missing",
                    f"Page {page_number}: {images_before - images_after} "
                    "original image(s) are missing from the reconstructed PDF.",
                    page_number,
                )
            if drawings_after < drawings_before - signature_drawings_removed:
                add_issue(
                    "warning",
                    "vector_drawings_missing",
                    f"Page {page_number}: vector drawing count changed from "
                    f"{drawings_before - signature_drawings_removed} to "
                    f"{drawings_after}.",
                    page_number,
                )

            page_reports.append(
                {
                    "page_number": page_number,
                    "original_width": round(float(source_rect.width), 2),
                    "original_height": round(float(source_rect.height), 2),
                    "translated_width": round(float(output_rect.width), 2),
                    "translated_height": round(float(output_rect.height), 2),
                    "original_rotation": int(original_page.rotation),
                    "translated_rotation": int(translated_page.rotation),
                    "original_text_elements": len(layout_page.elements),
                    "output_text_blocks": len(output_blocks),
                    "translated_text_elements_expected": page_expected,
                    "translated_text_elements_found": page_found,
                    "translated_text_elements_missing": page_expected - page_found,
                    "translated_text_elements_not_changed": page_not_changed,
                    "bbox_elements_measured": len(page_shifts),
                    "mean_bbox_anchor_shift_pt": (
                        round(sum(page_shifts) / len(page_shifts), 2)
                        if page_shifts
                        else None
                    ),
                    "max_bbox_anchor_shift_pt": (
                        round(max(page_shifts), 2) if page_shifts else None
                    ),
                    "overlap_count": page_overlap_count,
                    "text_overflow_elements": sum(
                        issue["page_number"] == page_number
                        and issue["code"] == "text_out_of_page"
                        for issue in issues
                    ),
                    "table_like_elements": sum(
                        any(
                            "table-like" in note.casefold()
                            for note in getattr(element, "notes", [])
                        )
                        for element in layout_page.elements
                    ),
                    "images_before": images_before,
                    "images_after": images_after,
                    "drawings_before": drawings_before,
                    "drawings_after": drawings_after,
                    "signature_candidates": len(page_regions),
                    "signature_uncertain": page_uncertain,
                    "signature_replacements_expected": page_accepted,
                    "signature_replacements_found": page_replacements,
                    "text_overflow_elements": 0,
                }
            )
            translated_not_changed += page_not_changed
            target_english_chars += output_english_chars

        if (
            layout_direction == "ne_to_en"
            and translated_expected > 0
            and target_english_chars == 0
        ):
            add_issue(
                "critical",
                "no_english_text",
                "PDF validation found no English text in the generated file "
                "for a Nepali-to-English job.",
            )

        if require_translated_text and (
            translated_expected == 0 or translated_found == 0
        ):
            add_issue(
                "critical",
                "no_translated_text",
                "PDF validation found no translated text in the generated file.",
            )

        validation = {
            "readable": True,
            "status": _validation_status(issues),
            "original_page_count": original.page_count,
            "page_count": translated.page_count,
            "page_count_preserved": translated.page_count == original.page_count,
            "original_text_elements": original_text_elements,
            "output_text_blocks": output_text_blocks,
            "translated_text_elements_expected": translated_expected,
            "translated_text_elements_found": translated_found,
            "translated_text_elements_missing": translated_expected
            - translated_found,
            "translated_text_elements_not_changed": translated_not_changed,
            "translation_not_applied": translation_not_applied,
            "unchanged_translations": unchanged_translations,
            "ambiguous_language_preserved": ambiguous_preserved,
            "skipped_translations": skipped_preserved,
            "original_text_remaining": original_text_remaining,
            "target_english_chars": target_english_chars,
            "bbox_elements_measured": len(bbox_shifts),
            "bbox_comparisons_truncated": (
                len(bbox_shifts) > _MAX_BBOX_COMPARISONS
            ),
            "bbox_comparisons": bbox_comparisons,
            "overlap_count": sum(
                page.get("overlap_count", 0) for page in page_reports
            ),
            "mean_bbox_anchor_shift_pt": (
                round(sum(bbox_shifts) / len(bbox_shifts), 2)
                if bbox_shifts
                else None
            ),
            "max_bbox_anchor_shift_pt": (
                round(max(bbox_shifts), 2) if bbox_shifts else None
            ),
            "critical_values_checked": critical_checked,
            "critical_values_missing": critical_missing,
            "numeric_mismatch_pages": numeric_mismatch_pages,
            "content_checked": validate_text_content,
            "images_before": sum(page.get("images_before", 0) for page in page_reports),
            "images_after": sum(page.get("images_after", 0) for page in page_reports),
            "drawings_before": sum(
                page.get("drawings_before", 0) for page in page_reports
            ),
            "drawings_after": sum(
                page.get("drawings_after", 0) for page in page_reports
            ),
            "signature_candidates": signature_candidates,
            "signature_candidates_uncertain": signature_uncertain,
            "signature_replacements_expected": signature_accepted,
            "signature_replacements_found": signature_replacements_found,
            "issue_counts": {
                severity: sum(
                    issue["severity"] == severity for issue in issues
                )
                for severity in ("critical", "warning", "informational")
            },
            "issues": issues,
            "pages": page_reports,
        }
        return validation, _dedupe(
            [
                issue["message"]
                for issue in issues
                if issue["severity"] != "informational"
            ]
        )
    finally:
        original.close()
        translated.close()


def _merge_reconstruction_metrics(validation: dict, result) -> None:
    metadata = result.metadata
    metric_names = {
        "font_size_reductions": "elements_font_reduced",
        "elements_expanded": "elements_expanded",
        "elements_truncated": "elements_truncated",
        "overlap_count": "overlaps",
        "images_before": "images_before",
        "images_after": "images_after",
        "drawings_before": "drawings_before",
        "drawings_after": "drawings_after",
    }
    for output_name, source_name in metric_names.items():
        reported = int(metadata.get(source_name, 0) or 0)
        if output_name == "overlap_count":
            validation[output_name] = max(
                int(validation.get(output_name, 0) or 0), reported
            )
        else:
            validation[output_name] = reported

    validation_pages = {
        page["page_number"]: page for page in validation.get("pages", [])
    }
    for reconstruction_page in result.pages:
        page_report = validation_pages.get(reconstruction_page.page_number)
        if page_report is not None:
            page_report.update(
                {
                    "font_size_reductions": reconstruction_page.elements_font_reduced,
                    "elements_expanded": reconstruction_page.elements_expanded,
                    "elements_truncated": reconstruction_page.elements_truncated,
                    "overlap_count": max(
                        int(page_report.get("overlap_count", 0) or 0),
                        reconstruction_page.overlaps,
                    ),
                }
            )

    severity_by_code = {
        "unresolved": "critical",
        "clipping": "critical",
        "missing-glyph": "critical",
        "overlap": "critical",
        "visual-overlap": "warning",
        "significant-shrink": "warning",
        "minor-shrink": "informational",
        "layout-expanded": "informational",
        "spacing-adjusted": "informational",
    }
    for warning in result.warnings:
        match = re.search(r"\[(?P<code>[a-z-]+)\]", warning)
        if not match:
            continue
        code = match.group("code")
        severity = severity_by_code.get(code)
        if severity is None or not _can_add_validation_issue(
            validation["issues"], severity
        ):
            continue
        page_match = re.search(r"\bPage\s+(\d+)\b", warning)
        element_match = re.search(r"\bElement\s+([^:]+):", warning)
        validation["issues"].append(
            {
                "severity": severity,
                "code": code.replace("-", "_"),
                "message": warning,
                "page_number": int(page_match.group(1)) if page_match else None,
                "element_id": element_match.group(1) if element_match else None,
            }
        )

    overflow_by_page: Counter[int] = Counter(
        issue["page_number"]
        for issue in validation["issues"]
        if issue["code"] in {"clipping", "text_out_of_page"}
        and issue["page_number"] is not None
    )
    validation["text_overflow_elements"] = sum(
        issue["code"] in {"clipping", "text_out_of_page"}
        for issue in validation["issues"]
    )
    for page_number, page_report in validation_pages.items():
        page_report["text_overflow_elements"] = overflow_by_page[page_number]

    validation["issue_counts"] = {
        severity: sum(
            issue["severity"] == severity for issue in validation["issues"]
        )
        for severity in ("critical", "warning", "informational")
    }
    validation["status"] = _validation_status(validation["issues"])


def _reconstruction_summary(result, validation: dict) -> dict:
    ocr_decisions = list(result.metadata.get("ocr_safety_decisions") or [])
    signature_decisions = list(result.metadata.get("signature_safety_decisions") or [])
    safety_decisions = {
        "ocr": {
            "total": len(ocr_decisions),
            "eligible": sum(1 for d in ocr_decisions if d.get("eligible_redaction")),
            "preserved": sum(1 for d in ocr_decisions if not d.get("eligible_redaction")),
            "redaction_annots_created": sum(
                int(d.get("redaction_annots_created") or 0) for d in ocr_decisions
            ),
            "reasons": {
                reason: sum(1 for d in ocr_decisions if d.get("reason") == reason)
                for reason in sorted({str(d.get("reason")) for d in ocr_decisions})
            },
            "decisions": ocr_decisions[:_MAX_WARNINGS],
        },
        "signatures": {
            "total": len(signature_decisions),
            "redacted": sum(1 for d in signature_decisions if d.get("action") == "redacted"),
            "preserved": sum(1 for d in signature_decisions if d.get("action") != "redacted"),
            "decisions": signature_decisions[:_MAX_WARNINGS],
        },
    }
    return {
        "page_count": result.page_count,
        "elements_inserted": result.elements_inserted,
        "elements_skipped": result.elements_skipped,
        "elements_expanded": int(result.metadata.get("elements_expanded", 0)),
        "elements_font_reduced": int(
            result.metadata.get("elements_font_reduced", 0)
        ),
        "elements_spacing_adjusted": int(
            result.metadata.get("elements_spacing_adjusted", 0)
        ),
        "elements_shifted": int(result.metadata.get("elements_shifted", 0)),
        "elements_truncated": int(
            result.metadata.get("elements_truncated", 0)
        ),
        "overlaps": max(
            int(result.metadata.get("overlaps", 0)),
            int(validation.get("overlap_count", 0)),
        ),
        "output_size": result.output_size,
        "images_before": int(result.metadata.get("images_before", 0)),
        "images_after": int(result.metadata.get("images_after", 0)),
        "drawings_before": int(result.metadata.get("drawings_before", 0)),
        "drawings_after": int(result.metadata.get("drawings_after", 0)),
        "signatures_replaced": int(
            result.metadata.get("signatures_replaced", 0)
        ),
        "elapsed_seconds": round(result.elapsed_seconds, 3),
        "safety_decisions": safety_decisions,
        "validation": validation,
    }



def _write_json_atomic(path: Path, payload: dict) -> None:
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    _write_atomic(path, data)


class JobManager:
    """Thread-safe registry of translation jobs and their output files."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.RLock()
        self._semaphore = threading.BoundedSemaphore(
            max(1, self.settings.max_concurrent_jobs)
        )
        self._base_dir = Path(self.settings.output_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Paths and cleanup
    # ------------------------------------------------------------------

    def _job_dir(self, job_id: str) -> Path:
        if not _JOB_ID_RE.match(job_id or ""):
            raise JobNotFoundError("Unknown or invalid job id.")
        return self._base_dir / job_id

    def _metadata_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "metadata.json"

    def _layout_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "layout.json"

    def _original_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "original.pdf"

    def _translated_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "translated.pdf"

    def _purge_expired(self) -> None:
        now = time.time()
        ttl = max(60, self.settings.job_ttl_seconds)
        with self._lock:
            expired_memory = [
                job.id
                for job in self._jobs.values()
                if job.status in _TERMINAL_STATES
                and now - job.updated_at > ttl
            ]
            for job_id in expired_memory:
                self._jobs.pop(job_id, None)
        if not self._base_dir.exists():
            return
        for child in self._base_dir.iterdir():
            if not child.is_dir() or not _JOB_ID_RE.match(child.name):
                continue
            with self._lock:
                if child.name in self._jobs:
                    job = self._jobs[child.name]
                    if job.status not in _TERMINAL_STATES:
                        continue
                    if now - job.updated_at <= ttl:
                        continue
            metadata = child / "metadata.json"
            try:
                modified = metadata.stat().st_mtime if metadata.exists() else child.stat().st_mtime
            except OSError:
                continue
            if now - modified > ttl:
                try:
                    shutil.rmtree(child)
                except OSError as exc:  # pragma: no cover - best effort cleanup
                    logger.warning("Could not clean expired job %s: %s", child.name, exc)

    # ------------------------------------------------------------------
    # Creation and execution
    # ------------------------------------------------------------------

    def create_job(
        self, content: bytes, filename: str | None, direction: str
    ) -> dict:
        parsed = parse_direction(direction)
        validate_pdf_upload(filename, content)
        _validate_pdf_structure(content)
        display_name = safe_filename(filename)
        job_id = uuid.uuid4().hex
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=False)
        _write_atomic(job_dir / "original.pdf", content)

        job = JobRecord(
            id=job_id,
            filename=display_name,
            direction=parsed,
            timeout_deadline=time.monotonic()
            + max(60, self.settings.job_timeout_seconds),
        )
        with self._lock:
            self._jobs[job_id] = job
        self._persist(job)
        self._purge_expired()

        thread = threading.Thread(
            target=self._thread_entry,
            args=(job_id,),
            name=f"kachuwa-job-{job_id[:8]}",
            daemon=True,
        )
        thread.start()
        return job.to_status_dict()

    def _thread_entry(self, job_id: str) -> None:
        with self._semaphore:
            try:
                self._execute(job_id)
            except Exception as exc:  # pragma: no cover - last-resort guard
                logger.exception("Unexpected job failure for %s", job_id)
                job = self._record(job_id)
                if job is not None:
                    self._fail(job, f"Unexpected processing error: {exc}")

    def _record(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _record_or_restore(self, job_id: str) -> JobRecord:
        job = self._record(job_id)
        if job is not None:
            return job

        payload = self._load_metadata(job_id)
        layout_path = self._layout_path(job_id)
        if not layout_path.is_file():
            raise JobNotReadyError("The saved layout is not available.")
        try:
            layout_data = json.loads(layout_path.read_text(encoding="utf-8"))
            layout = layout_service.DocumentLayout.from_dict(layout_data)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise JobNotReadyError("The saved layout could not be loaded.") from exc

        def timestamp(key: str, fallback: float) -> float:
            value = payload.get(key)
            if not isinstance(value, str):
                return fallback
            try:
                return datetime.fromisoformat(
                    value.replace("Z", "+00:00")
                ).timestamp()
            except ValueError:
                return fallback

        now = time.time()
        created_at = timestamp("created_at", now)
        restored = JobRecord(
            id=job_id,
            filename=payload.get("filename", ""),
            direction=payload.get("direction", ""),
            status=payload.get("status", "failed"),
            stage=payload.get("stage", "failed"),
            message=payload.get("message", ""),
            progress=float(payload.get("progress", 0.0) or 0.0),
            pages_processed=int(payload.get("pages_processed", 0) or 0),
            total_pages=int(payload.get("total_pages", 0) or 0),
            created_at=created_at,
            updated_at=timestamp("updated_at", created_at),
            finished_at=timestamp("updated_at", now),
            error=payload.get("error"),
            warnings=list(payload.get("warnings", [])),
            analysis=payload.get("analysis"),
            translation=payload.get("translation"),
            reconstruction=payload.get("reconstruction"),
            pages=list(payload.get("pages", [])),
            original_text=payload.get("original_text", ""),
            translated_text=payload.get("translated_text", ""),
            download_available=bool(payload.get("download_available")),
            translated_preview_available=bool(
                payload.get("translated_preview_available")
            ),
            layout_available=True,
            layout=layout,
        )
        with self._lock:
            existing = self._jobs.setdefault(job_id, restored)
        return existing

    def _update(
        self,
        job: JobRecord,
        *,
        status: str | None = None,
        stage: str | None = None,
        message: str | None = None,
        progress: float | None = None,
        pages_processed: int | None = None,
        total_pages: int | None = None,
        error: str | None = None,
    ) -> None:
        with job.lock:
            if job.cancelled and status not in _TERMINAL_STATES:
                raise JobTimeoutError("The job was cancelled.")
            if status is not None:
                job.status = status
            if stage is not None:
                job.stage = stage
            if message is not None:
                job.message = message
            if progress is not None:
                job.progress = round(min(100.0, max(0.0, progress)), 1)
            if pages_processed is not None:
                job.pages_processed = int(pages_processed)
            if total_pages is not None:
                job.total_pages = int(total_pages)
            if error is not None:
                job.error = error
            job.updated_at = time.time()

    def _check_alive(self, job: JobRecord) -> None:
        if job.cancelled:
            raise JobTimeoutError("The job was cancelled.")
        if (
            job.timeout_deadline is not None
            and time.monotonic() > job.timeout_deadline
        ):
            raise JobTimeoutError(
                "The job exceeded the configured processing time limit."
            )

    def _persist(self, job: JobRecord) -> None:
        try:
            job_dir = self._job_dir(job.id)
            job_dir.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(
                job_dir / "metadata.json", job.to_status_dict()
            )
        except Exception as exc:  # pragma: no cover - best effort
            logger.warning("Could not persist job metadata for %s: %s", job.id, exc)

    def _persist_layout(self, job: JobRecord, layout) -> None:
        try:
            payload = layout.to_dict()
            _write_json_atomic(self._layout_path(job.id), payload)
            with job.lock:
                job.layout_available = True
        except Exception as exc:  # pragma: no cover - best effort
            logger.warning("Could not persist layout JSON for %s: %s", job.id, exc)

    def _persist_review_state(self, job: JobRecord) -> None:
        try:
            if job.layout is None:
                raise JobNotReadyError("The saved layout is not available.")
            _write_json_atomic(self._layout_path(job.id), job.layout.to_dict())
            with job.lock:
                job.layout_available = True
            _write_json_atomic(
                self._metadata_path(job.id), job.to_status_dict()
            )
        except OSError as exc:
            logger.exception(
                "Could not persist human review changes for job %s", job.id
            )
            with job.lock:
                job.download_available = False
            raise JobError(
                f"Could not save human review changes: {exc}"
            ) from exc

    def _fail(self, job: JobRecord, message: str) -> None:
        with job.lock:
            job.status = "failed"
            job.stage = "failed"
            job.message = message
            job.error = message
            job.finished_at = time.time()
            job.updated_at = job.finished_at
        self._persist(job)

    def _execute(self, job_id: str) -> None:
        job = self._record(job_id)
        if job is None:
            return

        try:
            _settings = self.settings
            with job.lock:
                original = self._original_path(job.id).read_bytes()

            self._update(
                job,
                status="analyzing",
                stage="analyzing",
                message="Analysing PDF layout and detecting scanned pages…",
                progress=_ANALYSIS_START,
            )

            def analyze_progress(page_number: int, total: int, _stage: str) -> None:
                self._check_alive(job)
                fraction = (page_number / total) if total else 1.0
                self._update(
                    job,
                    progress=_ANALYSIS_START
                    + (_ANALYSIS_END - _ANALYSIS_START) * fraction,
                    pages_processed=page_number,
                    total_pages=total,
                    message=f"Analysed page {page_number} of {total}.",
                )

            layout = layout_service.analyze_pdf(
                original,
                job.filename,
                direction=job.direction,
                settings=_settings,
                progress=analyze_progress,
            )
            with job.lock:
                job.layout = layout
                job.total_pages = layout.total_pages
                job.pages_processed = layout.total_pages
                job.analysis = _analysis_summary(layout)
                job.pages = _page_summaries(layout)
                job.original_text = _document_text(layout, translated=False)
                job.warnings = _dedupe(
                    [
                        *layout.warnings,
                        *[
                            warning
                            for page in layout.pages
                            for warning in page.warnings
                        ],
                    ]
                )
            self._persist_layout(job, layout)
            self._persist(job)

            total_elements = layout.text_element_count
            if total_elements == 0:
                self._fail(
                    job,
                    "No translatable text was found. The PDF may be blank, "
                    "image-only without usable OCR, or the OCR language data "
                    "for Nepali/English may be missing.",
                )
                return

            self._update(
                job,
                status="translating",
                stage="translating",
                message=f"Translating {total_elements} text element(s)…",
                progress=_ANALYSIS_END,
                pages_processed=0,
                total_pages=layout.total_pages,
            )

            def translate_progress(done: int, total: int, _stage: str) -> None:
                self._check_alive(job)
                fraction = (done / total) if total else 1.0
                self._update(
                    job,
                    progress=_ANALYSIS_END
                    + (_TRANSLATION_END - _ANALYSIS_END) * fraction,
                    message=f"Translated {done} of {total} text element(s).",
                )

            service = get_translation_service()
            summary = service.translate_layout(
                layout, job.direction, progress=translate_progress
            )

            failed_count = int(summary.get("failed", 0) or 0)
            if summary.get("status") == "failed" or failed_count:
                failure_message = summary.get("translation_error")
                if not failure_message:
                    failure_message = (
                        f"{failed_count} text element(s) failed translation."
                        if failed_count
                        else "Translation failed for every text element."
                    )
                with job.lock:
                    job.translation = _translation_summary(summary, layout)
                    job.translation.update(_verification_summary({
                        "status": "disabled",
                        "items": [],
                    }))
                    job.translation["review_status"] = "not_required"
                    job.translation["review_items"] = []
                    job.pages = _page_summaries(layout)
                    job.translated_text = _document_text(layout, translated=True)
                    job.warnings = _dedupe(
                        [*job.warnings, *summary.get("warnings", [])]
                    )
                self._persist_layout(job, layout)
                self._fail(
                    job,
                    f"{failure_message} No translated PDF was generated.",
                )
                return

            verification = {
                "status": "disabled",
                "provider": None,
                "model": None,
                "total": 0,
                "passed": 0,
                "corrected": 0,
                "needs_review": 0,
                "failed": 0,
                "verification_review_required": False,
                "items": [],
                "warnings": [],
            }
            if self.settings.verification_enabled:
                direction_label = (
                    "Nepali-to-English"
                    if job.direction == "ne_to_en"
                    else "English-to-Nepali"
                )
                self._update(
                    job,
                    status="verifying",
                    stage="verifying",
                    message=f"Verifying {direction_label} translations with Gemini…",
                    progress=_TRANSLATION_END,
                )
                verification = get_verification_service().verify_layout(
                    layout,
                    release_primary=service.unload_model,
                )
                layout.metadata["verification"] = verification
            review_items = _review_items(layout)
            review_required = bool(review_items)
            with job.lock:
                job.translation = _translation_summary(summary, layout)
                job.translation.update(_verification_summary(verification))
                # Verification findings are informational. They must remain
                # visible to the user, but never gate reconstruction or
                # download; uncertain output already falls back to the
                # initial NLLB translation in the verifier service.
                verification_review_required = False
                job.translation["review_status"] = (
                    "available" if review_required else "not_required"
                )
                job.translation["review_items"] = review_items
                job.pages = _page_summaries(layout)
                job.translated_text = _document_text(layout, translated=True)
                review_warning = (
                    [
                        "Automated translation and verification can be incorrect. "
                        "Compare the source and final text before enabling PDF "
                        "download."
                    ]
                    if review_required
                    else []
                )
                job.warnings = _dedupe(
                    [
                        *job.warnings,
                        *summary.get("warnings", []),
                        *verification.get("warnings", []),
                        *review_warning,
                    ]
                )
            self._persist_layout(job, layout)

            translated_count = int(summary.get("translated", 0) or 0)
            skipped_count = int(summary.get("skipped", 0) or 0)
            if translated_count == 0 and skipped_count == 0 and failed_count == 0:
                self._fail(job, "No text could be sent to the translation model.")
                return

            has_signature_regions = any(
                page.signature_regions for page in layout.pages
            )
            if translated_count == 0 and not has_signature_regions:
                # Nothing required translation (already in the target script,
                # numeric-only content, etc.).  Produce an honest no-op copy so
                # the user still gets a downloadable PDF and full text output.
                self._update(
                    job,
                    status="reconstructing",
                    stage="reconstructing",
                    message="No elements required translation; writing output PDF…",
                    progress=_VERIFICATION_END,
                )
                validation, validation_warnings = _validate_reconstructed_pdf(
                    original,
                    original,
                    layout,
                    require_translated_text=False,
                )
                if validation["status"] == "critical":
                    with job.lock:
                        job.reconstruction = {
                            "page_count": layout.total_pages,
                            "elements_inserted": 0,
                            "elements_skipped": total_elements,
                            "output_size": len(original),
                            "validation": validation,
                        }
                        job.warnings = _dedupe(
                            [*job.warnings, *validation_warnings]
                        )
                    self._fail(
                        job,
                        "Critical PDF validation errors prevented download.",
                    )
                    return
                try:
                    _write_atomic(self._translated_path(job.id), original)
                except OSError as exc:
                    self._fail(job, f"Could not write the output PDF: {exc}")
                    return
                with job.lock:
                    job.warnings = _dedupe(
                        [
                            *job.warnings,
                            "No text elements required translation; the output "
                            "PDF is an unchanged copy of the original.",
                            *validation_warnings,
                        ]
                    )
                    job.reconstruction = {
                        "page_count": layout.total_pages,
                        "elements_inserted": 0,
                        "elements_skipped": total_elements,
                        "elements_expanded": 0,
                        "elements_font_reduced": 0,
                        "elements_spacing_adjusted": 0,
                        "elements_shifted": 0,
                        "elements_truncated": 0,
                        "overlaps": 0,
                        "output_size": len(original),
                        "images_before": sum(
                            page.image_count for page in layout.pages
                        ),
                        "images_after": sum(
                            page.image_count for page in layout.pages
                        ),
                        "drawings_before": sum(
                            page.drawing_count for page in layout.pages
                        ),
                        "drawings_after": sum(
                            page.drawing_count for page in layout.pages
                        ),
                        "elapsed_seconds": 0.0,
                        "validation": validation,
                    }
                    job.translated_preview_available = True
                    job.download_available = True
                    job.status = "completed"
                    job.stage = "completed"
                    job.message = "Completed with no text changes."
                    job.progress = _RECONSTRUCTION_END
                    job.pages_processed = layout.total_pages
                    job.finished_at = time.time()
                    job.updated_at = job.finished_at
                self._persist(job)
                return

            self._update(
                job,
                status="reconstructing",
                stage="reconstructing",
                message="Rebuilding the PDF with translated text…",
                progress=_TRANSLATION_END,
                pages_processed=0,
                total_pages=layout.total_pages,
            )

            def reconstruct_progress(page_number: int, total: int, _stage: str) -> None:
                self._check_alive(job)
                fraction = (page_number / total) if total else 1.0
                self._update(
                    job,
                    progress=_VERIFICATION_END
                    + (_RECONSTRUCTION_END - _VERIFICATION_END) * fraction,
                    pages_processed=page_number,
                    total_pages=total,
                    message=f"Reconstructed page {page_number} of {total}.",
                )

            result = reconstruction_service.reconstruct_document(
                original,
                layout,
                settings=_settings,
                progress=reconstruct_progress,
            )
            validation, validation_warnings = _validate_reconstructed_pdf(
                original,
                result.content,
                layout,
                require_translated_text=True,
            )
            _merge_reconstruction_metrics(validation, result)
            if validation["status"] == "critical":
                _write_atomic(self._translated_path(job.id), result.content)
                with job.lock:
                    job.reconstruction = _reconstruction_summary(
                        result, validation
                    )
                    job.warnings = _dedupe(
                        [*job.warnings, *result.warnings, *validation_warnings]
                    )
                    job.pages = _page_summaries(layout)
                    job.translated_preview_available = True
                    # The PDF was generated and reopened successfully for
                    # validation, so it remains downloadable. Critical layout
                    # issues are reported honestly but do not masquerade as a
                    # missing/corrupt output file.
                    job.download_available = True
                    job.status = "completed"
                    job.stage = "completed"
                    job.message = (
                        "Translation and PDF generation completed, but layout "
                        "validation reported critical issues. Download is "
                        "available; review the warnings before use."
                    )
                    job.progress = _RECONSTRUCTION_END
                    job.pages_processed = result.page_count
                    job.total_pages = result.page_count
                    job.finished_at = time.time()
                    job.updated_at = job.finished_at
                self._persist(job)
                return
            _write_atomic(self._translated_path(job.id), result.content)

            with job.lock:
                job.reconstruction = _reconstruction_summary(
                    result, validation
                )
                job.warnings = _dedupe(
                    [*job.warnings, *result.warnings, *validation_warnings]
                )
                job.translated_preview_available = True
                # The generated PDF is available immediately. Human review is
                # an optional post-processing workflow.
                job.download_available = True
                job.pages = _page_summaries(layout)
                reconstruction_warnings = {
                    page.page_number: list(page.warnings)
                    for page in result.pages
                }
                for page_summary in job.pages:
                    extra = reconstruction_warnings.get(
                        page_summary["page_number"]
                    )
                    if extra:
                        page_summary["warnings"] = _dedupe(
                            [*page_summary["warnings"], *extra]
                        )
                job.translated_text = _document_text(layout, translated=True)
                job.status = "completed"
                job.stage = "completed"
                job.message = (
                    "Translation and reconstruction completed. Optional human "
                    "review is available."
                    if review_required
                    else "Translation and reconstruction completed."
                )
                job.progress = _RECONSTRUCTION_END
                job.pages_processed = result.page_count
                job.total_pages = result.page_count
                job.finished_at = time.time()
                job.updated_at = job.finished_at
            self._persist(job)

        except JobTimeoutError as exc:
            self._fail(job, str(exc))
        except PDFExtractionError as exc:
            self._fail(job, str(exc))
        except reconstruction_service.MissingFontError as exc:
            self._fail(job, str(exc))
        except reconstruction_service.ReconstructionError as exc:
            translated = bool(
                (job.translation or {}).get("status") == "success"
            )
            self._fail(
                job,
                (
                    "Translation completed, but PDF reconstruction failed: "
                    f"{exc}"
                    if translated
                    else f"PDF reconstruction failed: {exc}"
                ),
            )
        except Exception as exc:
            logger.exception("Job %s failed", job_id)
            translated = bool(
                (job.translation or {}).get("status") == "success"
            )
            self._fail(
                job,
                (
                    "Translation completed, but PDF generation failed: "
                    f"{exc}"
                    if translated
                    else f"Processing failed: {exc}"
                ),
            )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_status(self, job_id: str, include_text: bool = True) -> dict:
        self._purge_expired()
        job = self._record(job_id)
        if job is not None:
            payload = job.to_status_dict()
        else:
            payload = self._load_metadata(job_id)
        if not include_text:
            payload["original_text"] = ""
            payload["translated_text"] = ""
            payload["pages"] = [
                {**page, "original_text": "", "translated_text": ""}
                for page in payload.get("pages", [])
            ]
            if payload.get("translation"):
                payload["translation"] = {
                    **payload["translation"],
                    "review_items": [],
                }
        return payload

    def update_translation_review_item(
        self,
        job_id: str,
        element_id: str,
        *,
        translated_text: str | None = None,
    ) -> dict:
        """Accept or correct one translated element without changing its source box."""
        self._purge_expired()
        job = self._record_or_restore(job_id)
        with job.lock:
            validation_status = (
                (job.reconstruction or {}).get("validation") or {}
            ).get("status")
            editable = job.status == "completed" or (
                job.status == "failed" and validation_status == "critical"
            )
            if not editable or job.layout is None:
                raise JobNotReadyError(
                    "This translation is not available for human review."
                )

            translation = job.translation or {}
            review_items = translation.get("review_items") or []
            review_item = next(
                (item for item in review_items if item["element_id"] == element_id),
                None,
            )
            if review_item is None:
                raise JobNotFoundError(
                    "The translated element was not found in this job."
                )
            element = next(
                (
                    candidate
                    for candidate in job.layout.iter_elements()
                    if candidate.id == element_id
                ),
                None,
            )
            if element is None:
                raise JobNotFoundError(
                    "The source layout for this element could not be found."
                )
            review_item.setdefault("page_number", element.page_number)
            review_item.setdefault("source_text", element.content or "")
            review_item.setdefault("bbox", list(element.bbox))
            review_item.setdefault(
                "machine_translation",
                review_item.get("translated_text", element.translated_text or ""),
            )
            review_item.setdefault("review_status", "pending")

            if translated_text is None:
                if not review_item.get("machine_translation"):
                    review_item["machine_translation"] = (
                        review_item.get("translated_text", "")
                    )
                review_item["review_status"] = (
                    "corrected"
                    if review_item.get("translated_text")
                    != review_item.get("machine_translation")
                    else "accepted"
                )
            else:
                corrected_text = translated_text.strip()
                if not corrected_text:
                    raise JobNotReadyError(
                        "A corrected translation cannot be empty."
                    )
                if not review_item.get("machine_translation"):
                    review_item["machine_translation"] = (
                        review_item.get("translated_text", "")
                    )
                review_item["translated_text"] = corrected_text
                review_item["review_status"] = "corrected"
                element.translated_text = corrected_text
                element.translation_status = "success"
                element.translation_error = None
                job.translated_text = _document_text(job.layout, translated=True)
                job.pages = _page_summaries(job.layout)

            translation["review_status"] = "available"
            job.translation = translation
            # Accepting the existing machine translation does not invalidate
            # the already validated PDF. A correction changes text and will
            # trigger a rebuild below; until then keep the previous PDF
            # downloadable if it exists.
            validation = (job.reconstruction or {}).get("validation") or {}
            if translated_text is None:
                job.download_available = bool(
                    job.download_available
                    or self._translated_path(job.id).exists()
                )
            else:
                # Correction requires rebuild; keep old downloadable state only
                # until rebuild starts in the caller (caller will mark pending).
                job.download_available = bool(
                    self._translated_path(job.id).exists()
                )
                job.translated_preview_available = False
            job.updated_at = time.time()
            corrected = translated_text is not None

        if corrected:
            try:
                self._translated_path(job.id).unlink(missing_ok=True)
            except OSError as exc:
                raise JobError(
                    f"Could not replace the previous translated PDF: {exc}"
                ) from exc
        self._persist_review_state(job)
        if corrected:
            return self._reconstruct_for_review(job, review_complete=False)
        return job.to_status_dict()

    def _reconstruct_for_review(
        self, job: JobRecord, *, review_complete: bool
    ) -> dict:
        with job.lock:
            if job.layout is None:
                raise JobNotReadyError("The saved layout is not available.")
            if job.status == "reconstructing":
                raise JobNotReadyError("PDF reconstruction is already running.")
            layout = job.layout
            job.status = "reconstructing"
            job.stage = "reconstructing"
            job.message = "Rebuilding and validating the reviewed translations…"
            job.progress = 75.0
            job.download_available = False
            job.finished_at = None
            job.updated_at = time.time()
        self._persist(job)

        try:
            original = self._original_path(job.id).read_bytes()
            result = reconstruction_service.reconstruct_document(
                original,
                layout,
                settings=self.settings,
            )
            validation, validation_warnings = _validate_reconstructed_pdf(
                original,
                result.content,
                layout,
                require_translated_text=True,
            )
            _merge_reconstruction_metrics(validation, result)
            _write_atomic(self._translated_path(job.id), result.content)
        except Exception as exc:
            logger.exception(
                "Could not rebuild reviewed PDF for job %s", job.id
            )
            self._fail(job, f"PDF reconstruction failed: {exc}")
            raise JobError(f"PDF reconstruction failed: {exc}") from exc

        critical = validation["status"] == "critical"
        with job.lock:
            translation = job.translation or {}
            if review_complete:
                translation["review_status"] = "reviewed"
            job.translation = translation
            job.reconstruction = _reconstruction_summary(result, validation)
            job.warnings = _dedupe(
                [*job.warnings, *result.warnings, *validation_warnings]
            )
            job.pages = _page_summaries(layout)
            reconstruction_warnings = {
                page.page_number: list(page.warnings) for page in result.pages
            }
            for page_summary in job.pages:
                extra = reconstruction_warnings.get(page_summary["page_number"])
                if extra:
                    page_summary["warnings"] = _dedupe(
                        [*page_summary["warnings"], *extra]
                    )
            job.translated_text = _document_text(layout, translated=True)
            job.translated_preview_available = True
            # The rebuilt PDF exists and was reopened for validation. Keep it
            # downloadable; report critical layout issues honestly.
            job.download_available = True
            job.status = "completed"
            job.stage = "completed"
            job.error = None
            job.message = (
                "PDF rebuilt, but layout validation reported critical issues. "
                "Download is available; review the warnings before use."
                if critical and review_complete
                else "Corrections were saved, but layout validation reported "
                "critical issues. Download is available; review the warnings "
                "before use."
                if critical
                else "Translation review recorded and the PDF passed revalidation."
                if review_complete
                else "Corrections were applied and the PDF was revalidated. "
                "The corrected PDF is available for download."
            )
            job.progress = 100.0
            job.pages_processed = result.page_count
            job.total_pages = result.page_count
            job.finished_at = time.time()
            job.updated_at = job.finished_at

        self._persist_review_state(job)
        return job.to_status_dict()

    def mark_translation_reviewed(self, job_id: str) -> dict:
        """Rebuild and validate only after each translation has been reviewed."""
        self._purge_expired()
        job = self._record_or_restore(job_id)
        with job.lock:
            translation = job.translation or {}
            review_status = translation.get("review_status", "not_required")
            if review_status == "not_required":
                return job.to_status_dict()
            validation_status = (
                (job.reconstruction or {}).get("validation") or {}
            ).get("status")
            editable = job.status == "completed" or (
                job.status == "failed" and validation_status == "critical"
            )
            if not editable or job.layout is None:
                raise JobNotReadyError(
                    "The translated PDF is not ready for review."
                )
            pending = [
                item["element_id"]
                for item in translation.get("review_items", [])
                if item.get("review_status", "pending") == "pending"
            ]
            if pending:
                raise JobNotReadyError(
                    f"Review or correct all translated elements first "
                    f"({len(pending)} pending)."
                )
        return self._reconstruct_for_review(job, review_complete=True)

    def _load_metadata(self, job_id: str) -> dict:
        path = self._metadata_path(job_id)
        if not path.exists():
            raise JobNotFoundError("Unknown or expired job.")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise JobNotFoundError("Job metadata could not be read.") from exc

    def get_layout(self, job_id: str) -> dict:
        job = self._record(job_id)
        if job is not None and job.layout is not None:
            return job.layout.to_dict()  # type: ignore[union-attr]
        path = self._layout_path(job_id)
        if not path.exists():
            raise JobNotReadyError("Layout JSON is not available yet.")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise JobNotReadyError("Layout JSON could not be read.") from exc

    def _pdf_source_path(self, job_id: str, source: str) -> Path:
        if source == "original":
            path = self._original_path(job_id)
        elif source == "translated":
            path = self._translated_path(job_id)
        else:
            # auto: prefer the reconstructed PDF, fall back to the upload.
            path = self._translated_path(job_id)
            if not path.exists():
                path = self._original_path(job_id)
        if not path.exists():
            if source == "translated":
                raise JobNotReadyError(
                    "The reconstructed PDF is not available yet."
                )
            raise JobNotFoundError("The original upload is no longer available.")
        return path

    def get_pdf_bytes(self, job_id: str, source: str = "translated") -> tuple[bytes, str]:
        if source == "translated":
            job = self._record(job_id)
            if job is not None:
                with job.lock:
                    available = job.download_available
            else:
                try:
                    available = bool(
                        self._load_metadata(job_id).get("download_available")
                    )
                except JobNotFoundError:
                    if not self._original_path(job_id).is_file():
                        raise
                    available = False
            if not available:
                raise JobNotReadyError(
                    "Review the source and translated text before downloading "
                    "the reconstructed PDF."
                )
        path = self._pdf_source_path(job_id, source)
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise JobNotFoundError("The PDF file could not be read.") from exc
        job = self._record(job_id)
        if job is not None:
            filename = job.filename
        else:
            metadata = self._load_metadata(job_id)
            stored_filename = metadata.get("filename")
            filename = safe_filename(
                stored_filename if isinstance(stored_filename, str) else None
            )
        if source == "translated":
            filename = _translated_filename(filename)
        return content, filename

    def render_preview(
        self, job_id: str, page_number: int = 1, source: str = "auto", dpi: int = 120
    ) -> bytes:
        path = self._pdf_source_path(job_id, source)
        try:
            document = pymupdf.open(path)
        except Exception as exc:
            raise JobNotReadyError("The PDF could not be opened for preview.") from exc
        try:
            if page_number < 1 or page_number > document.page_count:
                raise JobNotFoundError(
                    f"Page {page_number} does not exist; the PDF has "
                    f"{document.page_count} page(s)."
                )
            page = document.load_page(page_number - 1)
            # Cap the rendered size so huge pages cannot exhaust memory.
            zoom = max(0.2, dpi / 72.0)
            max_dimension = max(page.rect.width, page.rect.height) * zoom
            if max_dimension > 2200:
                zoom *= 2200 / max_dimension
            matrix = pymupdf.Matrix(zoom, zoom)
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            return pixmap.tobytes("png")
        finally:
            document.close()


def _translated_filename(filename: str) -> str:
    stem = filename[:-4] if filename.lower().endswith(".pdf") else filename
    stem = stem or "document"
    return f"{stem}-translated.pdf"


def _analysis_summary(layout) -> dict:
    pages = layout.pages
    elements = [element for page in pages for element in page.elements]
    confidences = [
        page.ocr_confidence
        for page in pages
        if page.ocr_confidence is not None
    ]
    return {
        "total_pages": layout.total_pages,
        "text_elements": layout.text_element_count,
        "nepali_elements_detected": sum(
            1
            for element in elements
            if element.detected_language == "nepali"
        ),
        "english_elements_detected": sum(
            1
            for element in elements
            if element.detected_language == "english"
        ),
        "ocr_generated_elements": sum(
            1 for element in elements if element.source == "ocr"
        ),
        "digital_pages": sum(1 for page in pages if page.source == "digital"),
        "scanned_pages": sum(1 for page in pages if page.source == "ocr"),
        "mixed_pages": sum(1 for page in pages if page.source == "mixed"),
        "empty_pages": sum(1 for page in pages if page.page_type == "empty"),
        "ocr_pages": sum(1 for page in pages if page.ocr_used),
        "mean_ocr_confidence": (
            round(sum(confidences) / len(confidences), 4)
            if confidences
            else None
        ),
        "ocr_low_confidence_words": sum(
            page.ocr_low_confidence_words for page in pages
        ),
        "ocr_invalid_bbox_words": sum(
            page.ocr_invalid_bbox_words for page in pages
        ),
        "ocr_clipped_bbox_words": sum(
            page.ocr_clipped_bbox_words for page in pages
        ),
        "ocr_low_resolution_pages": sum(
            1
            for page in pages
            if page.ocr_used
            and page.ocr_effective_dpi is not None
            and page.ocr_effective_dpi
            < get_settings().ocr_preprocess_low_dpi
        ),
        "signature_candidates": sum(
            len(page.signature_regions) for page in pages
        ),
        "signature_candidates_uncertain": sum(
            sum(
                1
                for region in page.signature_regions
                if region.status == "uncertain"
            )
            for page in pages
        ),
        "ambiguous_language_elements": sum(
            1
            for page in pages
            for element in page.elements
            if getattr(element, "detected_language", "") == "ambiguous"
        ),
        "source_language": layout.source_language,
        "target_language": layout.target_language,
        "warnings": list(layout.warnings),
    }


def _element_outcome_counts(elements) -> dict[str, int]:
    return {
        "translated": sum(
            1
            for element in elements
            if element.translation_status == "success"
            and element.translated_text != element.content
        ),
        "skipped": sum(
            1
            for element in elements
            if element.translation_status == "skipped"
            or (
                element.translation_status == "success"
                and element.translated_text == element.content
            )
        ),
        "failed": sum(
            1 for element in elements if element.translation_status == "failed"
        ),
        "empty": sum(
            1 for element in elements if element.translation_status == "empty"
        ),
    }


def _translation_summary(summary: dict, layout=None) -> dict:
    result = {
        "status": summary.get("status"),
        "total": int(summary.get("total", 0) or 0),
        "translated": int(summary.get("translated", 0) or 0),
        "skipped": int(summary.get("skipped", 0) or 0),
        "failed": int(summary.get("failed", 0) or 0),
        "empty": int(summary.get("empty", 0) or 0),
        "model": summary.get("model"),
        "provider": summary.get("provider"),
        "elapsed_seconds": round(
            float(summary.get("elapsed_seconds", 0.0) or 0.0), 3
        ),
        "translation_error": summary.get("translation_error"),
    }
    if layout is not None:
        elements = [
            element for page in layout.pages for element in page.elements
        ]
        result.update(_element_outcome_counts(elements))
    return result


def _verification_summary(summary: dict) -> dict:
    return {
        "verification_status": summary.get("status", "disabled"),
        "verification_provider": summary.get("provider"),
        "verification_model": summary.get("model"),
        "verification_total": int(summary.get("total", 0) or 0),
        "verification_passed": int(summary.get("passed", 0) or 0),
        "verification_corrected": int(summary.get("corrected", 0) or 0),
        "verification_needs_review": int(summary.get("needs_review", 0) or 0),
        "verification_failed": int(summary.get("failed", 0) or 0),
        "verification_review_required": bool(
            summary.get("needs_review") or summary.get("failed")
        ),
        "verification_items": list(summary.get("items") or []),
    }


def _review_items(layout, existing: list[dict] | None = None) -> list[dict]:
    existing_by_id = {
        item["element_id"]: item for item in existing or []
    }
    items: list[dict] = []
    for page in layout.pages:
        for element in page.elements:
            translated = (element.translated_text or "").strip()
            if element.translation_status != "success" or not translated:
                continue
            previous = existing_by_id.get(element.id, {})
            items.append(
                {
                    "page_number": page.page_number,
                    "element_id": element.id,
                    "source_text": element.content or "",
                    "translated_text": element.translated_text or "",
                    "machine_translation": previous.get(
                        "machine_translation",
                        element.initial_translation
                        or previous.get("translated_text", element.translated_text or ""),
                    ),
                    "bbox": list(element.bbox),
                    "review_status": previous.get("review_status", "pending"),
                    "initial_translation": element.initial_translation
                    or previous.get(
                        "initial_translation", element.translated_text or ""
                    ),
                    "verified_translation": (
                        (element.verification or {}).get("verified_translation")
                        if element.verification
                        else None
                    ),
                    "verification_status": (
                        (element.verification or {}).get("status")
                        if element.verification
                        else None
                    ),
                    "verification_issues": list(
                        (element.verification or {}).get("issues", [])
                    ),
                    "verification_confidence": (
                        (element.verification or {}).get("confidence")
                        if element.verification
                        else None
                    ),
                    "correction_reason": (
                        (element.verification or {}).get("correction_reason")
                        if element.verification
                        else None
                    ),
                    "proposed_translation": (
                        (element.verification or {}).get("proposed_translation")
                        if element.verification
                        else None
                    ),
                    "verification_failure_code": (
                        (element.verification or {}).get("failure_code")
                        if element.verification
                        else None
                    ),
                }
            )
    return items


def _document_text(layout, translated: bool) -> str:
    parts: list[str] = []
    for page in layout.pages:
        lines: list[str] = []
        for element in page.elements:
            if translated and element.translation_status == "success":
                text = element.translated_text or ""
            else:
                text = element.content or ""
            if text.strip():
                lines.append(text.strip())
        if lines:
            parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _page_summaries(layout) -> list[dict]:
    pages: list[dict] = []
    for page in layout.pages:
        original_lines: list[str] = []
        translated_lines: list[str] = []
        translated = failed = skipped = 0
        for element in page.elements:
            if element.content.strip():
                original_lines.append(element.content.strip())
            if element.translation_status == "success":
                translated += 1
                text = element.translated_text or element.content
            else:
                if element.translation_status == "failed":
                    failed += 1
                elif element.translation_status in {"skipped", "empty"}:
                    skipped += 1
                text = element.content
            if text.strip():
                translated_lines.append(text.strip())
        pages.append(
            {
                "page_number": page.page_number,
                "page_type": page.page_type,
                "source": page.source,
                "width": page.width,
                "height": page.height,
                "rotation": page.rotation,
                "ocr_used": page.ocr_used,
                "ocr_confidence": page.ocr_confidence,
                "ocr_languages": page.ocr_languages,
                "ocr_low_confidence_words": page.ocr_low_confidence_words,
                "ocr_invalid_bbox_words": page.ocr_invalid_bbox_words,
                "ocr_clipped_bbox_words": page.ocr_clipped_bbox_words,
                "ocr_effective_dpi": page.ocr_effective_dpi,
                "ocr_preprocessing": list(page.ocr_preprocessing),
                "ocr_rotation_correction": page.ocr_rotation_correction,
                "ocr_detected_language": page.ocr_detected_language,
                "element_count": len(page.elements),
                "translated_elements": translated,
                "failed_elements": failed,
                "skipped_elements": skipped,
                "original_text": "\n".join(original_lines),
                "translated_text": "\n".join(translated_lines),
                "warnings": list(page.warnings),
            }
        )
    return pages


_manager_lock = threading.Lock()
_manager: JobManager | None = None


def get_job_manager() -> JobManager:
    global _manager
    if _manager is None:
        with _manager_lock:
            if _manager is None:
                _manager = JobManager()
    return _manager


def reset_job_manager(settings: Settings | None = None) -> JobManager:
    """Replace the process-wide manager (used by tests)."""
    global _manager
    with _manager_lock:
        _manager = JobManager(settings=settings)
    return _manager
