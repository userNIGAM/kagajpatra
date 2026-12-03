"""Tesseract OCR integration.

The service renders a PDF page at a configurable DPI, asks Tesseract for word
boxes and confidences, then groups words back into reading-order lines.  All
geometry is converted from image pixels to unrotated PDF points so the
reconstruction service can place translated text at the original location.

Tesseract is deliberately configured by executable path: on Windows it is not
guaranteed to be on ``PATH``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pymupdf

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class OCRError(Exception):
    """Base class for OCR failures."""


class OCRUnavailableError(OCRError):
    """Tesseract or its Python wrapper is not available."""


class OCRLanguageError(OCRError):
    """A required Tesseract language pack is missing."""


class OCRPageError(OCRError):
    """Tesseract failed while processing one page."""


@dataclass
class OCRWord:
    text: str
    bbox: tuple[float, float, float, float]
    confidence: float


@dataclass
class OCRLine:
    text: str
    bbox: tuple[float, float, float, float]
    confidence: float
    block_num: int
    par_num: int
    line_num: int
    words: list[OCRWord] = field(default_factory=list)


@dataclass
class OCRPageResult:
    lines: list[OCRLine]
    dpi: int
    languages: str
    mean_confidence: float
    low_confidence_words: int = 0
    warnings: list[str] = field(default_factory=list)


def _import_pytesseract():
    try:
        import pytesseract
        from PIL import Image
    except Exception as exc:  # pragma: no cover - dependency issue
        raise OCRUnavailableError(
            "OCR dependencies are missing. Install pytesseract and Pillow "
            "(see backend/requirements.txt)."
        ) from exc
    return pytesseract, Image


def configure_tesseract(settings: Settings | None = None) -> str:
    """Point pytesseract at the configured executable and return its path."""
    pytesseract, _ = _import_pytesseract()
    settings = settings or get_settings()
    pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    return settings.tesseract_cmd


def available_languages(settings: Settings | None = None) -> list[str]:
    pytesseract, _ = _import_pytesseract()
    configure_tesseract(settings)
    try:
        return list(pytesseract.get_languages(config=""))
    except pytesseract.TesseractNotFoundError as exc:
        settings = settings or get_settings()
        raise OCRUnavailableError(
            "Tesseract OCR is not available. Expected executable at "
            f"'{settings.tesseract_cmd}'. Set KACHUWA_TESSERACT_CMD if it is "
            "installed elsewhere."
        ) from exc
    except Exception as exc:
        raise OCRUnavailableError(f"Could not query Tesseract languages: {exc}") from exc


def ensure_languages(
    languages: str | None = None,
    settings: Settings | None = None,
) -> list[str]:
    """Validate every language in ``nep+eng`` style list."""
    settings = settings or get_settings()
    requested = (languages or settings.ocr_languages or "nep+eng").split("+")
    requested = [item.strip() for item in requested if item.strip()]
    installed = available_languages(settings)
    missing = [item for item in requested if item not in installed]
    if missing:
        raise OCRLanguageError(
            "Tesseract is missing language data for: "
            + ", ".join(missing)
            + ". Install the corresponding traineddata files (available: "
            + ", ".join(installed)
            + ")."
        )
    return requested


def render_page_image(page: pymupdf.Page, dpi: int):
    """Render a page to a Pillow RGB image at the given DPI."""
    _, Image = _import_pytesseract()
    pixmap = page.get_pixmap(dpi=dpi, alpha=False)
    mode = "RGB" if pixmap.n == 3 else "RGBA"
    return Image.frombytes(mode, (pixmap.width, pixmap.height), pixmap.samples)


def _pixel_rect_to_pdf(
    page: pymupdf.Page,
    left: float,
    top: float,
    width: float,
    height: float,
    zoom: float,
) -> pymupdf.Rect:
    rect = pymupdf.Rect(
        left / zoom,
        top / zoom,
        (left + width) / zoom,
        (top + height) / zoom,
    )
    if page.rotation:
        rect = rect * page.derotation_matrix
    # Keep boxes inside the unrotated page.  Tesseract occasionally reports
    # boxes a pixel or two outside the rendered bitmap.
    page_rect = page.mediabox
    rect = rect & page_rect
    return rect


def ocr_page(
    page: pymupdf.Page,
    settings: Settings | None = None,
    languages: str | None = None,
    dpi: int | None = None,
) -> OCRPageResult:
    """Run Tesseract on one page and group words into lines."""
    settings = settings or get_settings()
    pytesseract, _ = _import_pytesseract()
    lang = languages or settings.ocr_languages or "nep+eng"
    dpi = dpi or settings.ocr_dpi
    ensure_languages(lang, settings)
    configure_tesseract(settings)

    image = render_page_image(page, dpi)
    config = f"--oem 3 --psm {max(0, settings.ocr_psm)}"
    try:
        data = pytesseract.image_to_data(
            image,
            lang=lang,
            config=config,
            output_type=pytesseract.Output.DICT,
        )
    except pytesseract.TesseractNotFoundError as exc:  # pragma: no cover
        raise OCRUnavailableError(
            f"Tesseract executable not found at '{settings.tesseract_cmd}'."
        ) from exc
    except Exception as exc:
        raise OCRPageError(
            f"Tesseract failed on page {page.number + 1}: {exc}"
        ) from exc

    zoom = dpi / 72.0
    grouped: dict[tuple[int, int, int], list[OCRWord]] = {}
    word_confidences: list[float] = []
    low_confidence_words = 0

    count = len(data.get("text", []))
    for index in range(count):
        text = (data["text"][index] or "").strip()
        if not text:
            continue
        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError):
            confidence = -1.0
        if confidence < 0:
            continue
        left = float(data["left"][index])
        top = float(data["top"][index])
        width = float(data["width"][index])
        height = float(data["height"][index])
        if width <= 0 or height <= 0:
            continue
        rect = _pixel_rect_to_pdf(page, left, top, width, height, zoom)
        if rect.is_empty:
            continue
        key = (
            int(data["block_num"][index]),
            int(data["par_num"][index]),
            int(data["line_num"][index]),
        )
        grouped.setdefault(key, []).append(
            OCRWord(
                text=text,
                bbox=(rect.x0, rect.y0, rect.x1, rect.y1),
                confidence=confidence,
            )
        )
        word_confidences.append(confidence)
        if confidence < settings.ocr_min_confidence:
            low_confidence_words += 1

    lines: list[OCRLine] = []
    for key in sorted(grouped):
        words = grouped[key]
        if not words:
            continue
        # Words are returned left-to-right already for LTR text.  Sorting by
        # x keeps table columns sane while preserving Tesseract's line breaks.
        words.sort(key=lambda word: word.bbox[0])
        text = " ".join(word.text for word in words).strip()
        if not text:
            continue
        x0 = min(word.bbox[0] for word in words)
        y0 = min(word.bbox[1] for word in words)
        x1 = max(word.bbox[2] for word in words)
        y1 = max(word.bbox[3] for word in words)
        confidence = sum(word.confidence for word in words) / len(words)
        lines.append(
            OCRLine(
                text=text,
                bbox=(x0, y0, x1, y1),
                confidence=round(confidence / 100.0, 4),
                block_num=key[0],
                par_num=key[1],
                line_num=key[2],
                words=words,
            )
        )

    mean_confidence = (
        sum(word_confidences) / len(word_confidences) if word_confidences else 0.0
    )
    warnings: list[str] = []
    if not lines:
        warnings.append(
            f"OCR found no text on page {page.number + 1} at {dpi} DPI."
        )
    if low_confidence_words:
        warnings.append(
            f"Page {page.number + 1}: {low_confidence_words} OCR word(s) below "
            f"{settings.ocr_min_confidence:.0f}% confidence; review them manually."
        )

    logger.info(
        "OCR page %s: %s line(s), mean confidence %.1f%% (%s)",
        page.number + 1,
        len(lines),
        mean_confidence,
        lang,
    )
    return OCRPageResult(
        lines=lines,
        dpi=dpi,
        languages=lang,
        mean_confidence=round(mean_confidence / 100.0, 4),
        low_confidence_words=low_confidence_words,
        warnings=warnings,
    )
