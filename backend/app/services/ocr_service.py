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
import re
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
    pixel_bbox: tuple[float, float, float, float] | None = None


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
    invalid_bbox_words: int = 0
    clipped_bbox_words: int = 0
    effective_dpi: float | None = None
    preprocessing: list[str] = field(default_factory=list)
    rotation_correction: int = 0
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


def _render_page(page: pymupdf.Page, dpi: int):
    _, Image = _import_pytesseract()
    pixmap = page.get_pixmap(dpi=dpi, alpha=False)
    mode = "RGB" if pixmap.n == 3 else "RGBA"
    image = Image.frombytes(mode, (pixmap.width, pixmap.height), pixmap.samples)
    return image, (pixmap.x, pixmap.y)


def _effective_image_dpi(page: pymupdf.Page) -> float | None:
    """Estimate the effective DPI of the largest image on the visible page."""
    try:
        image_infos = page.get_image_info()
    except Exception:  # pragma: no cover - defensive for unusual PDFs
        return None

    candidates: list[tuple[float, float]] = []
    for info in image_infos:
        bbox = info.get("bbox")
        if not bbox:
            continue
        rect = pymupdf.Rect(bbox)
        if rect.is_empty:
            continue
        width = float(info.get("width", 0) or 0)
        height = float(info.get("height", 0) or 0)
        if width <= 0 or height <= 0:
            continue
        effective = min(width * 72.0 / rect.width, height * 72.0 / rect.height)
        candidates.append((_rect_area(rect), effective))
    return max(candidates, default=(0.0, 0.0), key=lambda item: item[0])[1] or None


def _rect_area(rect: pymupdf.Rect) -> float:
    return max(0.0, rect.width) * max(0.0, rect.height)


def _detect_rotation(image, pytesseract, settings: Settings) -> tuple[int, float]:
    if not settings.ocr_detect_orientation:
        return 0, 0.0
    try:
        output = pytesseract.image_to_osd(image, config="--psm 0")
    except Exception as exc:
        logger.debug("Tesseract orientation detection was unavailable: %s", exc)
        return 0, 0.0

    rotation_match = re.search(r"Rotate:\s*(\d+)", output)
    confidence_match = re.search(r"Orientation confidence:\s*([\d.]+)", output)
    if not rotation_match or not confidence_match:
        return 0, 0.0
    rotation = int(rotation_match.group(1)) % 360
    confidence = float(confidence_match.group(1))
    if rotation not in {0, 90, 180, 270}:
        return 0, confidence
    if confidence < settings.ocr_orientation_min_confidence:
        return 0, confidence
    return rotation, confidence


def _preprocess_image(image, effective_dpi: float | None, settings: Settings):
    """Enhance only low-resolution/low-contrast scans; keep the PDF untouched."""
    if not settings.ocr_preprocess:
        return image, []

    from PIL import ImageFilter, ImageOps, ImageStat

    gray = ImageOps.grayscale(image)
    extrema = gray.getextrema()
    low_contrast = extrema[1] - extrema[0] < 160 or ImageStat.Stat(gray).stddev[0] < 45
    low_resolution = (
        effective_dpi is not None
        and effective_dpi < settings.ocr_preprocess_low_dpi
    )
    if not low_contrast and not low_resolution:
        return image, []

    enhanced = ImageOps.autocontrast(gray, cutoff=1)
    enhanced = enhanced.filter(
        ImageFilter.UnsharpMask(radius=1, percent=120, threshold=3)
    )
    changes = ["grayscale", "autocontrast", "sharpen"]
    if low_resolution:
        changes.append(f"low effective resolution ({effective_dpi:.0f} DPI)")
    return enhanced, changes


def _ocr_data_quality(data: dict) -> tuple[int, float]:
    confidences: list[float] = []
    for text, value in zip(data.get("text", []), data.get("conf", [])):
        if not (text or "").strip():
            continue
        try:
            confidence = float(value)
        except (TypeError, ValueError):
            continue
        if confidence >= 0:
            confidences.append(confidence)
    if not confidences:
        return 0, 0.0
    return len(confidences), sum(confidences) / len(confidences)


def _pixel_rect_to_pdf(
    page: pymupdf.Page,
    left: float,
    top: float,
    width: float,
    height: float,
    zoom: float,
    pixmap_origin: tuple[int, int] = (0, 0),
    image_size: tuple[int, int] | None = None,
    rotation_correction: int = 0,
) -> tuple[pymupdf.Rect, tuple[float, float, float, float], bool]:
    """Map Tesseract pixels back through preprocessing and PDF page rotation."""
    corners = [
        (left, top),
        (left + width, top),
        (left, top + height),
        (left + width, top + height),
    ]
    image_width, image_height = image_size or (0, 0)
    mapped_pixels: list[tuple[float, float]] = []
    for x, y in corners:
        if rotation_correction == 90:
            x, y = y, image_height - x
        elif rotation_correction == 180:
            x, y = image_width - x, image_height - y
        elif rotation_correction == 270:
            x, y = image_width - y, x
        x += pixmap_origin[0]
        y += pixmap_origin[1]
        mapped_pixels.append((x, y))

    pixel_bbox = (
        min(point[0] for point in mapped_pixels),
        min(point[1] for point in mapped_pixels),
        max(point[0] for point in mapped_pixels),
        max(point[1] for point in mapped_pixels),
    )
    points = [
        pymupdf.Point(x / zoom, y / zoom) for x, y in mapped_pixels
    ]
    if page.rotation:
        points = [point * page.derotation_matrix for point in points]
    rect = pymupdf.Rect(
        min(point.x for point in points),
        min(point.y for point in points),
        max(point.x for point in points),
        max(point.y for point in points),
    )
    page_rect = pymupdf.Rect(
        0.0, 0.0, float(page.cropbox.width), float(page.cropbox.height)
    )
    clipped = rect & page_rect
    was_clipped = any(
        abs(left_value - right_value) > 0.01
        for left_value, right_value in zip(tuple(rect), tuple(clipped))
    )
    return clipped, pixel_bbox, was_clipped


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

    image, pixmap_origin = _render_page(page, dpi)
    rendered_size = image.size
    effective_dpi = _effective_image_dpi(page)
    rotation_correction, orientation_confidence = _detect_rotation(
        image, pytesseract, settings
    )
    if rotation_correction:
        image = image.rotate(-rotation_correction, expand=True)
    config = f"--oem 3 --psm {max(0, settings.ocr_psm)}"

    def run_ocr(candidate):
        return pytesseract.image_to_data(
            candidate,
            lang=lang,
            config=config,
            output_type=pytesseract.Output.DICT,
        )

    try:
        data = run_ocr(image)
    except pytesseract.TesseractNotFoundError as exc:  # pragma: no cover
        raise OCRUnavailableError(
            f"Tesseract executable not found at '{settings.tesseract_cmd}'."
        ) from exc
    except Exception as exc:
        raise OCRPageError(
            f"Tesseract failed on page {page.number + 1}: {exc}"
        ) from exc

    enhanced_image, attempted_preprocessing = _preprocess_image(
        image, effective_dpi, settings
    )
    preprocessing: list[str] = []
    if attempted_preprocessing:
        try:
            enhanced_data = run_ocr(enhanced_image)
        except Exception as exc:
            logger.warning(
                "Enhanced OCR retry failed on page %s: %s",
                page.number + 1,
                exc,
            )
            preprocessing.append("enhanced pass failed; original OCR retained")
        else:
            original_count, original_confidence = _ocr_data_quality(data)
            enhanced_count, enhanced_confidence = _ocr_data_quality(enhanced_data)
            coverage = enhanced_count / max(1, original_count)
            if (
                enhanced_count > 0
                and coverage >= 0.9
                and enhanced_confidence >= original_confidence + 1.0
            ):
                image = enhanced_image
                data = enhanced_data
                preprocessing = attempted_preprocessing
            else:
                preprocessing.append(
                    "enhanced pass rejected; original OCR retained to preserve "
                    "recognized-word coverage"
                )

    zoom = dpi / 72.0
    grouped: dict[tuple[int, int, int], list[OCRWord]] = {}
    word_confidences: list[float] = []
    low_confidence_words = 0
    invalid_bbox_words = 0
    clipped_bbox_words = 0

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
            invalid_bbox_words += 1
            continue
        rect, pixel_bbox, was_clipped = _pixel_rect_to_pdf(
            page,
            left,
            top,
            width,
            height,
            zoom,
            pixmap_origin=pixmap_origin,
            image_size=rendered_size,
            rotation_correction=rotation_correction,
        )
        if rect.is_empty:
            invalid_bbox_words += 1
            continue
        if was_clipped:
            clipped_bbox_words += 1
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
                pixel_bbox=pixel_bbox,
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
    if invalid_bbox_words:
        warnings.append(
            f"Page {page.number + 1}: {invalid_bbox_words} OCR word(s) had "
            "invalid or off-page bounding boxes and were not used."
        )
    if clipped_bbox_words:
        warnings.append(
            f"Page {page.number + 1}: {clipped_bbox_words} OCR word box(es) "
            "crossed the visible page edge and were clipped to the page."
        )
    if orientation_confidence < settings.ocr_orientation_min_confidence:
        logger.info(
            "OCR orientation for page %s was inconclusive (confidence %.1f)",
            page.number + 1,
            orientation_confidence,
        )

    logger.info(
        "OCR page %s: %s line(s), mean confidence %.1f%% (%s; %.0f effective DPI)",
        page.number + 1,
        len(lines),
        mean_confidence,
        lang,
        effective_dpi or 0.0,
    )
    return OCRPageResult(
        lines=lines,
        dpi=dpi,
        languages=lang,
        mean_confidence=round(mean_confidence / 100.0, 4),
        low_confidence_words=low_confidence_words,
        invalid_bbox_words=invalid_bbox_words,
        clipped_bbox_words=clipped_bbox_words,
        effective_dpi=round(effective_dpi, 1) if effective_dpi else None,
        preprocessing=preprocessing,
        rotation_correction=rotation_correction,
        warnings=warnings,
    )
