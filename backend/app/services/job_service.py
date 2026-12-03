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
    r"(?<![\w])\d[\d,]*(?:\.\d+)?%?(?![\w])"
)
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
    layout_available: bool = False
    cancelled: bool = False
    timeout_deadline: float | None = None
    layout: object | None = field(default=None, repr=False)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def elapsed_seconds(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.time()
        return max(0.0, end - self.created_at)

    def to_status_dict(self) -> dict:
        preview_base = f"/api/pdf/jobs/{self.id}/preview"
        has_translated = self.download_available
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
            "pages": list(self.pages),
            "original_text": self.original_text,
            "translated_text": self.translated_text,
            "preview_available": True,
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
    translated_expected = 0
    translated_found = 0
    critical_checked = 0
    critical_missing = 0
    numeric_mismatch_pages = 0
    original_text_elements = sum(len(page.elements) for page in layout.pages)
    output_text_blocks = 0
    bbox_shifts: list[float] = []
    bbox_comparisons: list[dict] = []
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
        if len(issues) >= _MAX_WARNINGS:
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
            compact_page_text = _compact_content(translated_page_text)
            output_blocks = _text_block_records(translated_page)
            output_spans = _text_span_records(translated_page)
            output_text_blocks += len(output_blocks)
            page_expected = 0
            page_found = 0
            page_shifts: list[float] = []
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
                element_occurrences: Counter[str] = Counter()
                for element in layout_page.elements:
                    if element.translation_status not in {"success", "skipped"}:
                        continue
                    expected_text = (element.translated_text or "").strip()
                    compact_expected = _compact_content(expected_text)
                    if not compact_expected:
                        continue
                    translated_expected += 1
                    page_expected += 1
                    available_occurrences = compact_page_text.count(
                        compact_expected
                    )
                    if element_occurrences[compact_expected] < available_occurrences:
                        translated_found += 1
                        page_found += 1
                        element_occurrences[compact_expected] += 1
                    else:
                        add_issue(
                            "critical",
                            "missing_translated_text",
                            f"Page {page_number}: translated text for element "
                            f"{element.id} was not found in the generated PDF.",
                            page_number,
                            element.id,
                        )
                        continue

                    matching_spans = [
                        (text, bbox)
                        for text, bbox in output_spans
                        if compact_expected in _compact_content(text)
                    ]
                    if matching_spans:
                        source_bbox_value = getattr(element, "bbox", None)
                        if source_bbox_value is not None:
                            source_bbox = pymupdf.Rect(source_bbox_value)
                            alignment = getattr(element, "alignment", "left")
                            source_anchor = _bbox_anchor(source_bbox, alignment)
                            output_bbox = min(
                                (bbox for _text, bbox in matching_spans),
                                key=lambda bbox: math.hypot(
                                    _bbox_anchor(bbox, alignment)[0]
                                    - source_anchor[0],
                                    _bbox_anchor(bbox, alignment)[1]
                                    - source_anchor[1],
                                ),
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
                                            round(value, 2)
                                            for value in source_bbox
                                        ),
                                        "translated_bbox": tuple(
                                            round(value, 2)
                                            for value in output_bbox
                                        ),
                                        "anchor_shift_pt": round(shift, 2),
                                    }
                                )

                source_text = "\n".join(
                    element.content for element in layout_page.elements
                )
                normalized_output = unicodedata.normalize(
                    "NFKC", translated_page_text
                ).translate(_PDF_DASHES)
                for element in layout_page.elements:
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

            images_before = len(original_page.get_image_info())
            images_after = len(translated_page.get_image_info())
            drawings_before = len(original_page.get_drawings())
            drawings_after = len(translated_page.get_drawings())
            if images_after < images_before:
                add_issue(
                    "warning",
                    "images_missing",
                    f"Page {page_number}: {images_before - images_after} "
                    "original image(s) are missing from the reconstructed PDF.",
                    page_number,
                )
            if drawings_after < drawings_before:
                add_issue(
                    "warning",
                    "vector_drawings_missing",
                    f"Page {page_number}: vector drawing count changed from "
                    f"{drawings_before} to {drawings_after}.",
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
                    "bbox_elements_measured": len(page_shifts),
                    "mean_bbox_anchor_shift_pt": (
                        round(sum(page_shifts) / len(page_shifts), 2)
                        if page_shifts
                        else None
                    ),
                    "max_bbox_anchor_shift_pt": (
                        round(max(page_shifts), 2) if page_shifts else None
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
                    "text_overflow_elements": 0,
                }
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
            "bbox_elements_measured": len(bbox_shifts),
            "bbox_comparisons_truncated": (
                len(bbox_shifts) > _MAX_BBOX_COMPARISONS
            ),
            "bbox_comparisons": bbox_comparisons,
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
        validation[output_name] = int(metadata.get(source_name, 0) or 0)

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
                    "overlap_count": reconstruction_page.overlaps,
                }
            )

    severity_by_code = {
        "unresolved": "critical",
        "clipping": "critical",
        "missing-glyph": "critical",
        "overlap": "warning",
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
        if severity is None or len(validation["issues"]) >= _MAX_WARNINGS:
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
        if issue["code"] == "clipping" and issue["page_number"] is not None
    )
    validation["text_overflow_elements"] = sum(
        issue["code"] == "clipping" for issue in validation["issues"]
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
        "overlaps": int(result.metadata.get("overlaps", 0)),
        "output_size": result.output_size,
        "images_before": int(result.metadata.get("images_before", 0)),
        "images_after": int(result.metadata.get("images_after", 0)),
        "drawings_before": int(result.metadata.get("drawings_before", 0)),
        "drawings_after": int(result.metadata.get("drawings_after", 0)),
        "elapsed_seconds": round(result.elapsed_seconds, 3),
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

            with job.lock:
                job.translation = _translation_summary(summary)
                job.pages = _page_summaries(layout)
                job.translated_text = _document_text(layout, translated=True)
                job.warnings = _dedupe([*job.warnings, *summary.get("warnings", [])])
            self._persist_layout(job, layout)

            if summary.get("status") == "failed":
                self._fail(
                    job,
                    summary.get("translation_error")
                    or "Translation failed for every text element.",
                )
                return

            translated_count = int(summary.get("translated", 0) or 0)
            skipped_count = int(summary.get("skipped", 0) or 0)
            failed_count = int(summary.get("failed", 0) or 0)
            if translated_count == 0 and skipped_count == 0 and failed_count == 0:
                self._fail(job, "No text could be sent to the translation model.")
                return

            if translated_count == 0:
                # Nothing required translation (already in the target script,
                # numeric-only content, etc.).  Produce an honest no-op copy so
                # the user still gets a downloadable PDF and full text output.
                self._update(
                    job,
                    status="reconstructing",
                    stage="reconstructing",
                    message="No elements required translation; writing output PDF…",
                    progress=_TRANSLATION_END,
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
                    progress=_TRANSLATION_END
                    + (_RECONSTRUCTION_END - _TRANSLATION_END) * fraction,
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
                with job.lock:
                    job.reconstruction = _reconstruction_summary(
                        result, validation
                    )
                    job.warnings = _dedupe(
                        [*job.warnings, *result.warnings, *validation_warnings]
                    )
                    job.pages = _page_summaries(layout)
                self._fail(
                    job,
                    "Critical PDF validation errors prevented download.",
                )
                return
            _write_atomic(self._translated_path(job.id), result.content)

            with job.lock:
                job.reconstruction = _reconstruction_summary(
                    result, validation
                )
                job.warnings = _dedupe(
                    [*job.warnings, *result.warnings, *validation_warnings]
                )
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
                job.message = "Translation and reconstruction completed."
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
            self._fail(job, f"PDF reconstruction failed: {exc}")
        except Exception as exc:
            logger.exception("Job %s failed", job_id)
            self._fail(job, f"Processing failed: {exc}")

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
        return payload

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
    confidences = [
        page.ocr_confidence
        for page in pages
        if page.ocr_confidence is not None
    ]
    return {
        "total_pages": layout.total_pages,
        "text_elements": layout.text_element_count,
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
        "source_language": layout.source_language,
        "target_language": layout.target_language,
        "warnings": list(layout.warnings),
    }


def _translation_summary(summary: dict) -> dict:
    return {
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
