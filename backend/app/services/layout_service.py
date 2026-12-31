"""Unified document layout analysis for digital and scanned PDF pages.

Every page is classified independently as ``digital``, ``scanned``, ``mixed``
or ``empty``.  Digital pages use PyMuPDF's span/line/block metadata (font,
size, colour, flags, bbox).  Scanned pages are rendered and processed with
Tesseract.  Both sources are normalised into the same element structure with
stable IDs so translated text can be mapped back to the original location.
"""

from __future__ import annotations

import logging
import re
import statistics
import uuid
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import pymupdf

from app.config import Settings, get_settings
from app.services import ocr_service
from app.services.language_service import classify_text
from app.services.signature_service import SignatureRegion, detect_signature_regions
from app.services.pdf_encoding import DecodeStats, PageTextDecoder
from app.services.pdf_extractor import (
    EncryptedPDFError,
    InvalidPDFError,
    PDFExtractionError,
    safe_filename,
    validate_pdf_upload,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]

_WHITESPACE_RE = re.compile(r"[ \t\u00a0]+")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")


@dataclass
class FontInfo:
    name: str
    size: float
    color: int
    flags: int
    bold: bool = False
    italic: bool = False
    serif: bool = False
    mono: bool = False
    ascender: float | None = None
    descender: float | None = None

    @property
    def color_hex(self) -> str:
        value = int(self.color) & 0xFFFFFF
        return f"#{value:06x}"


@dataclass
class SpanInfo:
    text: str
    bbox: tuple[float, float, float, float]
    origin: tuple[float, float] | None
    font: FontInfo
    direction: tuple[float, float] | None = None
    confidence: float = 1.0
    source_bbox_px: tuple[float, float, float, float] | None = None


@dataclass
class LineInfo:
    bbox: tuple[float, float, float, float]
    text: str
    spans: list[SpanInfo] = field(default_factory=list)


@dataclass
class LayoutElement:
    id: str
    page_number: int
    type: str
    content: str
    bbox: tuple[float, float, float, float]
    source: str
    font: FontInfo
    confidence: float
    alignment: str = "left"
    block_number: int | None = None
    line_number: int | None = None
    translated_text: str | None = None
    initial_translation: str | None = None
    verification: dict | None = None
    translation_status: str = "pending"
    translation_error: str | None = None
    direction: tuple[float, float] | None = None
    spans: list[SpanInfo] = field(default_factory=list)
    lines: list[LineInfo] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    detected_language: str = "unknown"
    content_kind: str = "text"
    classification_confidence: float = 0.0

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])


@dataclass
class LayoutPage:
    page_number: int
    width: float
    height: float
    rotation: int
    page_type: str
    source: str
    elements: list[LayoutElement] = field(default_factory=list)
    digital_char_count: int = 0
    text_area_ratio: float = 0.0
    image_area_ratio: float = 0.0
    image_count: int = 0
    drawing_count: int = 0
    ocr_used: bool = False
    ocr_confidence: float | None = None
    ocr_languages: str | None = None
    ocr_low_confidence_words: int = 0
    ocr_invalid_bbox_words: int = 0
    ocr_clipped_bbox_words: int = 0
    ocr_effective_dpi: float | None = None
    ocr_preprocessing: list[str] = field(default_factory=list)
    ocr_rotation_correction: int = 0
    ocr_detected_language: str | None = None
    signature_regions: list[SignatureRegion] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def text_element_count(self) -> int:
        return len(self.elements)


@dataclass
class DocumentLayout:
    document_id: str
    filename: str
    total_pages: int
    pages: list[LayoutPage]
    source_language: str | None = None
    target_language: str | None = None
    direction: str | None = None
    coordinate_space: str = "unrotated_pdf_points"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    warnings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> DocumentLayout:
        pages: list[LayoutPage] = []
        for page_data in payload.get("pages", []):
            elements: list[LayoutElement] = []
            for element_data in page_data.get("elements", []):
                element = dict(element_data)
                element["bbox"] = tuple(element["bbox"])
                element["font"] = FontInfo(**element["font"])
                element["direction"] = (
                    tuple(element["direction"])
                    if element.get("direction") is not None
                    else None
                )
                element["spans"] = [
                    _span_from_dict(span) for span in element.get("spans", [])
                ]
                element["lines"] = [
                    _line_from_dict(line) for line in element.get("lines", [])
                ]
                elements.append(LayoutElement(**element))

            page = dict(page_data)
            page["elements"] = elements
            page["signature_regions"] = [
                SignatureRegion(**region)
                if isinstance(region, dict)
                else region
                for region in page.get("signature_regions", [])
            ]
            pages.append(LayoutPage(**page))

        return cls(
            document_id=payload["document_id"],
            filename=payload["filename"],
            total_pages=payload["total_pages"],
            pages=pages,
            source_language=payload.get("source_language"),
            target_language=payload.get("target_language"),
            direction=payload.get("direction"),
            coordinate_space=payload.get(
                "coordinate_space", "unrotated_pdf_points"
            ),
            created_at=payload["created_at"],
            warnings=list(payload.get("warnings", [])),
            metadata=dict(payload.get("metadata", {})),
        )

    def iter_elements(self) -> Iterable[LayoutElement]:
        for page in self.pages:
            yield from page.elements

    @property
    def text_element_count(self) -> int:
        return sum(len(page.elements) for page in self.pages)


def _span_from_dict(payload: dict) -> SpanInfo:
    return SpanInfo(
        text=payload["text"],
        bbox=tuple(payload["bbox"]),
        origin=tuple(payload["origin"]) if payload.get("origin") else None,
        font=FontInfo(**payload["font"]),
        direction=tuple(payload["direction"])
        if payload.get("direction") is not None
        else None,
        confidence=payload.get("confidence", 1.0),
        source_bbox_px=tuple(payload["source_bbox_px"])
        if payload.get("source_bbox_px") is not None
        else None,
    )


def _line_from_dict(payload: dict) -> LineInfo:
    return LineInfo(
        bbox=tuple(payload["bbox"]),
        text=payload["text"],
        spans=[_span_from_dict(span) for span in payload.get("spans", [])],
    )


class LayoutAnalysisError(PDFExtractionError):
    code = "layout_analysis_failed"


def _clean_text(value: str) -> str:
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = _WHITESPACE_RE.sub(" ", value)
    return value.strip()


def _union(rects: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    if not rects:
        return (0.0, 0.0, 0.0, 0.0)
    return (
        min(rect[0] for rect in rects),
        min(rect[1] for rect in rects),
        max(rect[2] for rect in rects),
        max(rect[3] for rect in rects),
    )


def _rect_area(rect: tuple[float, float, float, float]) -> float:
    return max(0.0, rect[2] - rect[0]) * max(0.0, rect[3] - rect[1])


def _intersection_area(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _font_from_span(span: dict) -> FontInfo:
    flags = int(span.get("flags", 0) or 0)
    return FontInfo(
        name=str(span.get("font", "") or ""),
        size=round(float(span.get("size", 0.0) or 0.0), 2),
        color=int(span.get("color", 0) or 0),
        flags=flags,
        bold=bool(flags & 16),
        italic=bool(flags & 2),
        serif=bool(flags & 4),
        mono=bool(flags & 8),
        ascender=span.get("ascender"),
        descender=span.get("descender"),
    )


def _dominant_font(spans: list[SpanInfo], fallback_size: float = 10.0) -> FontInfo:
    if not spans:
        return FontInfo(
            name="",
            size=round(float(fallback_size), 2),
            color=0,
            flags=0,
        )
    best = max(spans, key=lambda span: len(span.text))
    return best.font


def _alignment_for_block(
    block_bbox: tuple[float, float, float, float],
    line_bboxes: list[tuple[float, float, float, float]],
    page_bbox: tuple[float, float, float, float],
    left_margin: float,
    right_margin: float,
) -> str:
    if not line_bboxes:
        return "left"
    block_width = max(0.0, block_bbox[2] - block_bbox[0])
    centered = 0
    right = 0
    for line in line_bboxes:
        left_gap = line[0] - block_bbox[0]
        right_gap = block_bbox[2] - line[2]
        if abs(left_gap - right_gap) <= 3.0 and min(left_gap, right_gap) >= 3.0:
            centered += 1
        if right_gap <= 3.0 and left_gap >= 8.0:
            right += 1
    if centered >= max(1, len(line_bboxes) // 2 + 1):
        return "center"
    if right >= max(1, len(line_bboxes) // 2 + 1):
        return "right"
    # Single-line headings are often centred or right aligned relative to the
    # page text margins rather than their own block.
    if len(line_bboxes) == 1:
        line = line_bboxes[0]
        left_gap = line[0] - left_margin
        right_gap = right_margin - line[2]
        if left_gap > 10 and right_gap > 10 and abs(left_gap - right_gap) <= 8:
            return "center"
        if right_gap <= 8 and left_gap > 20:
            return "right"
    if block_width <= 0:
        return "left"
    return "left"


def _text_blocks(page: pymupdf.Page) -> list[dict]:
    # TEXT_INHIBIT_SPACES stops PyMuPDF from synthesising U+0020 characters for
    # visual gaps.  Legacy Nepali fonts often use code 32 for a real letter, so
    # an invented space would be decoded as that letter.
    flags = pymupdf.TEXTFLAGS_DICT | pymupdf.TEXT_INHIBIT_SPACES
    data = page.get_text("dict", flags=flags)
    return [block for block in data.get("blocks", []) if block.get("type") == 0]


def _page_geometry(page: pymupdf.Page) -> tuple[float, float]:
    box = page.cropbox
    return float(box.width), float(box.height)


def _image_metrics(page: pymupdf.Page) -> tuple[float, int]:
    page_area = max(1.0, page.cropbox.width * page.cropbox.height)
    rects: list[tuple[float, float, float, float]] = []
    try:
        for info in page.get_image_info():
            bbox = info.get("bbox")
            if bbox and len(bbox) == 4:
                rects.append(tuple(float(value) for value in bbox))
    except Exception:  # pragma: no cover - defensive for odd PDFs
        logger.debug("Could not read image info on page %s", page.number + 1)
    area = min(page_area, sum(_rect_area(rect) for rect in rects))
    return area / page_area, len(rects)


def _digital_elements(
    page: pymupdf.Page,
    page_number: int,
    page_bbox: tuple[float, float, float, float],
) -> tuple[list[LayoutElement], int, float, list[str], DecodeStats]:
    # PyMuPDF reports text-dict geometry in unrotated page coordinates, which is
    # exactly the space used for redaction and reinsertion.  Only OCR results
    # need de-rotation because they start from a rendered (rotated) bitmap.
    blocks = _text_blocks(page)
    warnings: list[str] = []
    decoder = PageTextDecoder(page)
    if decoder.has_legacy_fonts:
        # Decode the legacy ASCII font layer in place before any downstream
        # grouping or language detection sees the text.
        for block in blocks:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    span["text"] = decoder.decode(
                        span.get("text", ""), str(span.get("font", ""))
                    )

    spans_for_area: list[tuple[float, float, float, float]] = []
    char_count = 0
    all_blocks: list[dict] = []
    for block in blocks:
        block_spans: list[dict] = []
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = _clean_text(span.get("text", ""))
                if text:
                    block_spans.append(span)
                    spans_for_area.append(tuple(float(v) for v in span["bbox"]))
                    char_count += len(text)
        if block_spans:
            all_blocks.append(block)

    left_margin = min(
        (float(b["bbox"][0]) for b in all_blocks), default=page_bbox[0]
    )
    right_margin = max(
        (float(b["bbox"][2]) for b in all_blocks), default=page_bbox[2]
    )

    elements: list[LayoutElement] = []
    for block_index, block in enumerate(all_blocks):
        spans: list[SpanInfo] = []
        lines: list[LineInfo] = []
        styles: set[tuple] = set()
        for line in block.get("lines", []):
            line_spans: list[SpanInfo] = []
            for span in line.get("spans", []):
                text = _clean_text(span.get("text", ""))
                if not text:
                    continue
                font = _font_from_span(span)
                bbox = tuple(float(v) for v in span["bbox"])
                direction = line.get("dir")
                line_spans.append(
                    SpanInfo(
                        text=text,
                        bbox=bbox,
                        origin=tuple(float(v) for v in span["origin"])
                        if span.get("origin")
                        else None,
                        font=font,
                        direction=tuple(float(v) for v in direction)
                        if direction
                        else None,
                    )
                )
                styles.add((font.name, round(font.size, 1), font.color, font.flags))
            if not line_spans:
                continue
            line_text = "".join(span.text for span in line_spans)
            line_bbox = tuple(float(v) for v in line["bbox"])
            lines.append(LineInfo(bbox=line_bbox, text=line_text, spans=line_spans))
            spans.extend(line_spans)

        if not spans:
            continue

        block_sizes = [span.font.size for span in spans if span.font.size > 0]
        gap_threshold = max(
            24.0, statistics.median(block_sizes) * 3.0 if block_sizes else 24.0
        )
        line_segments = [
            _split_line_spans(line.spans, gap_threshold) for line in lines
        ]
        split_by_line = any(len(segments) > 1 for segments in line_segments)
        split_by_row = _lines_have_table_gaps(lines, gap_threshold)

        if split_by_line or split_by_row:
            # Table-like block: keep each cell/column separate so translated
            # text does not flow across borders into the next column.  PyMuPDF
            # sometimes emits each table cell as its own line inside one block,
            # so both span gaps and same-row line gaps have to be considered.
            for line, segments in zip(lines, line_segments):
                for segment in segments:
                    segment_content = "".join(
                        span.text for span in segment
                    ).strip()
                    if not segment_content:
                        continue
                    segment_bbox = _union([span.bbox for span in segment])
                    segment_font = _dominant_font(segment)
                    elements.append(
                        LayoutElement(
                            id=f"p{page_number}-e{len(elements) + 1}",
                            page_number=page_number,
                            type="text",
                            content=segment_content,
                            bbox=segment_bbox,
                            source="digital",
                            font=segment_font,
                            confidence=1.0,
                            alignment="left",
                            block_number=block_index,
                            direction=segment[0].direction if segment else None,
                            spans=list(segment),
                            lines=[
                                LineInfo(
                                    bbox=segment_bbox,
                                    text=segment_content,
                                    spans=list(segment),
                                )
                            ],
                            notes=[
                                "Split from a table-like text block into a "
                                "separate column/cell."
                            ],
                        )
                    )
            continue

        content = " ".join(line.text for line in lines if line.text).strip()
        if not content:
            continue
        block_bbox = tuple(float(v) for v in block["bbox"])
        font = _dominant_font(spans)
        alignment = _alignment_for_block(
            block_bbox,
            [line.bbox for line in lines],
            page_bbox,
            left_margin,
            right_margin,
        )
        notes: list[str] = []
        if len(styles) > 1:
            notes.append(
                "Mixed inline styles were normalised to the dominant style when "
                "the translated paragraph was reinserted."
            )
        element = LayoutElement(
            id=f"p{page_number}-e{len(elements) + 1}",
            page_number=page_number,
            type="text",
            content=content,
            bbox=block_bbox,
            source="digital",
            font=font,
            confidence=1.0,
            alignment=alignment,
            block_number=block_index,
            direction=lines[0].spans[0].direction if lines and lines[0].spans else None,
            spans=spans,
            lines=lines,
            notes=notes,
        )
        elements.append(element)

    if decoder.has_legacy_fonts:
        stats = decoder.stats
        if stats.legacy_without_devanagari:
            warnings.append(
                f"Page {page_number}: legacy Nepali fonts were found but the "
                "text layer did not decode into Devanagari; OCR will be used "
                "instead of translating unreadable glyph codes."
            )
        elif stats.bad_ratio > 0.15:
            warnings.append(
                f"Page {page_number}: legacy Nepali text decoded with "
                f"{stats.bad_ratio * 100:.0f}% unmapped characters; review the "
                "translated text for artefacts."
            )

    page_area = max(1.0, page_bbox[2] * page_bbox[3])
    text_area = min(page_area, sum(_rect_area(rect) for rect in spans_for_area))
    return elements, char_count, text_area / page_area, warnings, decoder.stats


def _split_line_spans(
    spans: list[SpanInfo], threshold: float
) -> list[list[SpanInfo]]:
    if not spans:
        return []
    segments: list[list[SpanInfo]] = [[spans[0]]]
    for previous, span in zip(spans, spans[1:]):
        gap = span.bbox[0] - previous.bbox[2]
        if gap > threshold:
            segments.append([span])
        else:
            segments[-1].append(span)
    return segments


def _lines_have_table_gaps(lines: list[LineInfo], threshold: float) -> bool:
    """Detect table cells emitted by PyMuPDF as separate same-row lines.

    A block that contains ``Rent`` and ``25,000`` on the same baseline is one
    visual row with two cells, not the sentence "Rent 25,000".  Joining such
    lines would make translations flow across the table borders.
    """
    for index, first in enumerate(lines):
        for second in lines[index + 1 :]:
            overlap = min(first.bbox[3], second.bbox[3]) - max(
                first.bbox[1], second.bbox[1]
            )
            if overlap <= 0:
                continue
            smaller_height = max(
                1.0,
                min(
                    first.bbox[3] - first.bbox[1],
                    second.bbox[3] - second.bbox[1],
                ),
            )
            if overlap / smaller_height < 0.5:
                continue
            if first.bbox[2] <= second.bbox[0]:
                gap = second.bbox[0] - first.bbox[2]
            elif second.bbox[2] <= first.bbox[0]:
                gap = first.bbox[0] - second.bbox[2]
            else:
                continue
            if gap > threshold:
                return True
    return False


def _ocr_font_size(text: str, heights: list[float]) -> float:
    """Estimate a usable point size from Tesseract word-box heights.

    Tesseract boxes tightly bound the ink.  Uppercase text is roughly cap
    height (about 0.7 em), while lines with descenders are closer to the full
    em box.  A single factor therefore under- or over-estimates real text.
    """
    if not heights:
        return 10.0
    average = sum(heights) / len(heights)
    letters = [char for char in text if char.isalpha()]
    uppercase = sum(1 for char in letters if char.isupper())
    if letters and uppercase / len(letters) > 0.8:
        factor = 1.28
    elif any(char in "gjpqy" for char in text.lower()):
        factor = 1.02
    else:
        factor = 1.18
    return round(max(5.0, average * factor), 2)


def _split_line_words(words: list, threshold: float) -> list[list]:
    if not words:
        return []
    segments: list[list] = [[words[0]]]
    for previous, word in zip(words, words[1:]):
        gap = word.bbox[0] - previous.bbox[2]
        if gap > threshold:
            segments.append([word])
        else:
            segments[-1].append(word)
    return segments


def _make_ocr_element(
    page_number: int,
    index: int,
    block_num: int,
    par_num: int,
    words: list,
    source_lines: list,
    notes: list[str],
) -> LayoutElement | None:
    if not words:
        return None
    words = sorted(words, key=lambda word: word.bbox[0])
    content = " ".join(word.text for word in words).strip()
    if not content:
        return None
    bbox = _union([word.bbox for word in words])
    confidence = sum(word.confidence for word in words) / len(words) / 100.0
    heights = [max(1.0, word.bbox[3] - word.bbox[1]) for word in words]
    size = _ocr_font_size(content, heights)
    font = FontInfo(name="OCR", size=size, color=0, flags=0)
    word_spans = [
        SpanInfo(
            text=word.text,
            bbox=word.bbox,
            origin=None,
            font=font,
            direction=(1.0, 0.0),
            confidence=round(word.confidence / 100.0, 4),
            source_bbox_px=word.pixel_bbox,
        )
        for word in words
    ]
    line_infos = [
        LineInfo(
            bbox=line.bbox,
            text=line.text,
            spans=[
                SpanInfo(
                    text=word.text,
                    bbox=word.bbox,
                    origin=None,
                    font=font,
                    direction=(1.0, 0.0),
                    confidence=round(word.confidence / 100.0, 4),
                    source_bbox_px=word.pixel_bbox,
                )
                for word in line.words
            ],
        )
        for line in source_lines
    ]
    return LayoutElement(
        id=f"p{page_number}-e{index}",
        page_number=page_number,
        type="text",
        content=content,
        bbox=bbox,
        source="ocr",
        font=font,
        confidence=round(confidence, 4),
        alignment="left",
        block_number=block_num,
        line_number=par_num,
        direction=(1.0, 0.0),
        spans=word_spans,
        lines=line_infos,
        notes=notes,
    )


def _ocr_elements(
    page: pymupdf.Page,
    page_number: int,
    page_bbox: tuple[float, float, float, float],
    settings: Settings,
) -> tuple[list[LayoutElement], ocr_service.OCRPageResult, list[str]]:
    result = ocr_service.ocr_page(page, settings)
    warnings = list(result.warnings)
    groups: dict[tuple[int, int], list] = {}
    for line in result.lines:
        groups.setdefault((line.block_num, line.par_num), []).append(line)

    elements: list[LayoutElement] = []
    for (block_num, par_num), lines in sorted(groups.items()):
        lines = sorted(lines, key=lambda line: (line.bbox[1], line.bbox[0]))
        if not lines:
            continue
        heights = [max(1.0, line.bbox[3] - line.bbox[1]) for line in lines]
        median_height = statistics.median(heights) if heights else 10.0
        gap_threshold = max(18.0, median_height * 2.6)
        line_segments = [
            _split_line_words(line.words, gap_threshold) for line in lines
        ]
        split_table = any(len(segments) > 1 for segments in line_segments)

        if split_table:
            # Table-like paragraph: keep each cell/segment separate so columns
            # are not merged into one translated paragraph.
            for line, segments in zip(lines, line_segments):
                for segment in segments:
                    notes = [
                        "Split from a table-like OCR paragraph into a separate "
                        "column/cell."
                    ]
                    element = _make_ocr_element(
                        page_number,
                        len(elements) + 1,
                        block_num,
                        par_num,
                        segment,
                        [line],
                        notes,
                    )
                    if element is not None:
                        elements.append(element)
            continue

        content = " ".join(line.text for line in lines).strip()
        if not content:
            continue
        bbox = _union([line.bbox for line in lines])
        confidence = sum(line.confidence for line in lines) / len(lines)
        size = _ocr_font_size(content, heights)
        font = FontInfo(name="OCR", size=size, color=0, flags=0)
        word_spans = [
            SpanInfo(
                text=word.text,
                bbox=word.bbox,
                origin=None,
                font=font,
                direction=(1.0, 0.0),
                confidence=round(word.confidence / 100.0, 4),
                source_bbox_px=word.pixel_bbox,
            )
            for line in lines
            for word in line.words
        ]
        line_infos = [
            LineInfo(
                bbox=line.bbox,
                text=line.text,
                spans=[
                    SpanInfo(
                        text=word.text,
                        bbox=word.bbox,
                        origin=None,
                        font=font,
                        direction=(1.0, 0.0),
                        confidence=round(word.confidence / 100.0, 4),
                        source_bbox_px=word.pixel_bbox,
                    )
                    for word in line.words
                ],
            )
            for line in lines
        ]
        notes: list[str] = []
        if confidence < settings.ocr_min_confidence / 100.0:
            notes.append(
                f"Low OCR confidence ({confidence * 100:.0f}%); review manually."
            )
        elements.append(
            LayoutElement(
                id=f"p{page_number}-e{len(elements) + 1}",
                page_number=page_number,
                type="text",
                content=content,
                bbox=bbox,
                source="ocr",
                font=font,
                confidence=round(confidence, 4),
                alignment="left",
                block_number=block_num,
                line_number=par_num,
                direction=(1.0, 0.0),
                spans=word_spans,
                lines=line_infos,
                notes=notes,
            )
        )
    if not elements:
        warnings.append(
            f"OCR found no usable text on page {page_number} at {result.dpi} DPI."
        )
    return elements, result, warnings


def _infer_language(elements: list[LayoutElement]) -> str | None:
    text = " ".join(element.content for element in elements)
    if not text.strip():
        return None
    deva = len(_DEVANAGARI_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    if deva and latin:
        return "mixed"
    return "npi" if deva else "eng" if latin else None


def analyze_pdf(
    content: bytes,
    filename: str | None = None,
    direction: str | None = None,
    settings: Settings | None = None,
    progress: ProgressCallback | None = None,
    enable_ocr: bool = True,
) -> DocumentLayout:
    """Analyse every page and return a normalised layout document."""
    settings = settings or get_settings()
    # Reuse the existing validation/encryption rules so behaviour is
    # consistent with the extraction endpoint.
    if direction:
        from app.services.translation_service import parse_direction

        parse_direction(direction)

    validate_pdf_upload(filename, content)
    display_name = safe_filename(filename)
    try:
        document = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise InvalidPDFError(
            "Could not open the PDF. The file may be corrupt or have an unsupported structure."
        ) from exc

    try:
        if document.needs_pass:
            raise EncryptedPDFError(
                "This PDF is password-protected. Please remove the password and upload it again."
            )
        total = document.page_count
        if total <= 0:
            raise InvalidPDFError("The PDF does not contain any pages.")

        pages: list[LayoutPage] = []
        document_warnings: list[str] = []
        for index in range(total):
            page_number = index + 1
            page = document.load_page(index)
            width, height = _page_geometry(page)
            page_bbox = (0.0, 0.0, width, height)
            image_area_ratio, image_count = _image_metrics(page)
            drawing_count = 0
            try:
                drawing_count = len(page.get_drawings())
            except Exception:  # pragma: no cover - defensive
                pass

            (
                digital_elements,
                char_count,
                text_area_ratio,
                digital_warnings,
                decode_stats,
            ) = _digital_elements(page, page_number, page_bbox)
            legacy_decode_failed = decode_stats.legacy_without_devanagari
            if legacy_decode_failed:
                # Treat undecodable legacy glyphs as if there were no text so
                # the OCR branch can recover the page instead of translating
                # control characters.
                char_count = 0
            has_digital = char_count >= settings.min_digital_text_chars
            has_sparse_digital = 0 < char_count < settings.min_digital_text_chars
            has_images = image_area_ratio >= 0.15

            page_warnings = list(digital_warnings)
            if has_digital and has_images:
                page_type = "mixed"
            elif has_digital:
                page_type = "digital"
            elif legacy_decode_failed or has_images or has_sparse_digital:
                page_type = "scanned"
            elif char_count > 0:
                page_type = "digital"
            else:
                page_type = "empty"

            elements: list[LayoutElement] = []
            ocr_used = False
            ocr_confidence: float | None = None
            ocr_languages: str | None = None
            ocr_low_confidence_words = 0
            ocr_invalid_bbox_words = 0
            ocr_clipped_bbox_words = 0
            ocr_effective_dpi: float | None = None
            ocr_preprocessing: list[str] = []
            ocr_rotation_correction = 0
            ocr_detected_language: str | None = None

            # Use digital text whenever it is substantive.  OCR only sparse or
            # image-only pages to avoid duplicating an existing text layer.
            use_digital = has_digital or (char_count > 0 and not has_images)
            if use_digital:
                elements.extend(digital_elements)

            if enable_ocr and not use_digital and page_type in {"scanned", "mixed", "empty"}:
                if page_type == "empty" and image_count == 0:
                    page_warnings.append(
                        f"Page {page_number} has no text and no images; nothing to OCR."
                    )
                else:
                    try:
                        ocr_elements, ocr_result, ocr_warnings = (
                            _ocr_elements(page, page_number, page_bbox, settings)
                        )
                        ocr_confidence = ocr_result.mean_confidence
                        ocr_languages = ocr_result.languages
                        ocr_low_confidence_words = ocr_result.low_confidence_words
                        ocr_invalid_bbox_words = ocr_result.invalid_bbox_words
                        ocr_clipped_bbox_words = ocr_result.clipped_bbox_words
                        ocr_effective_dpi = ocr_result.effective_dpi
                        ocr_preprocessing = list(ocr_result.preprocessing)
                        ocr_rotation_correction = ocr_result.rotation_correction
                        ocr_detected_language = _infer_language(ocr_elements)
                        page_warnings.extend(ocr_warnings)
                        elements.extend(ocr_elements)
                        ocr_used = True
                    except ocr_service.OCRError as exc:
                        page_warnings.append(
                            f"Page {page_number}: OCR failed: {exc}"
                        )
                        document_warnings.append(
                            f"Page {page_number} requires OCR but it failed: {exc}"
                        )

            # Avoid duplicate OCR text when a sparse digital text layer already
            # covers the same region (hybrid PDFs).
            if use_digital and elements:
                pass

            if page.rotation:
                page_warnings.append(
                    f"Page {page_number} is rotated {page.rotation}°; coordinates "
                    "were mapped back to the unrotated page for reconstruction."
                )
            if ocr_used and ocr_confidence is not None and ocr_confidence < 0.6:
                page_warnings.append(
                    f"Page {page_number}: mean OCR confidence is "
                    f"{ocr_confidence * 100:.0f}%. Review the output."
                )
            if not elements:
                page_warnings.append(
                    f"Page {page_number} has no translatable text elements."
                )

            for element in elements:
                classification = classify_text(element.content)
                element.detected_language = classification.language
                element.content_kind = classification.kind
                element.classification_confidence = classification.confidence
                if classification.language == "ambiguous":
                    element.notes.append(
                        "Devanagari content was classified as ambiguous and will "
                        "be preserved unless document context establishes Nepali."
                    )

            signature_regions = detect_signature_regions(
                page, page_number, elements
            )
            for region in signature_regions:
                if region.confidence < settings.signature_auto_replace_min_confidence:
                    region.status = "uncertain"
                    page_warnings.append(
                        f"Page {page_number}: signature candidate {region.id} "
                        "was flagged as uncertain and left unchanged."
                    )

            pages.append(
                LayoutPage(
                    page_number=page_number,
                    width=round(width, 2),
                    height=round(height, 2),
                    rotation=int(page.rotation),
                    page_type=page_type,
                    source=(
                        "ocr"
                        if ocr_used and not use_digital
                        else "mixed"
                        if ocr_used and use_digital
                        else "digital"
                        if use_digital
                        else "none"
                    ),
                    elements=elements,
                    digital_char_count=char_count,
                    text_area_ratio=round(text_area_ratio, 4),
                    image_area_ratio=round(image_area_ratio, 4),
                    image_count=image_count,
                    drawing_count=drawing_count,
                    ocr_used=ocr_used,
                    ocr_confidence=ocr_confidence,
                    ocr_languages=ocr_languages,
                    ocr_low_confidence_words=ocr_low_confidence_words,
                    ocr_invalid_bbox_words=ocr_invalid_bbox_words,
                    ocr_clipped_bbox_words=ocr_clipped_bbox_words,
                    ocr_effective_dpi=ocr_effective_dpi,
                    ocr_preprocessing=ocr_preprocessing,
                    ocr_rotation_correction=ocr_rotation_correction,
                    ocr_detected_language=ocr_detected_language,
                    signature_regions=signature_regions,
                    warnings=page_warnings,
                )
            )
            if progress:
                progress(page_number, total, "analyzing")

        if not any(page.elements for page in pages):
            document_warnings.append(
                "No text elements were found in this PDF. The document may be "
                "image-only, blank, or the OCR languages may be unavailable."
            )

        source_language = None
        target_language = None
        if direction:
            from app.services.translation_service import DIRECTION_LANGUAGE_CODES

            source_code, target_code = DIRECTION_LANGUAGE_CODES[direction]
            source_language = source_code.split("_")[0]
            target_language = target_code.split("_")[0]
        else:
            source_language = _infer_language(
                [element for page in pages for element in page.elements]
            )

        layout = DocumentLayout(
            document_id=uuid.uuid4().hex,
            filename=display_name,
            total_pages=total,
            pages=pages,
            source_language=source_language,
            target_language=target_language,
            direction=direction,
            warnings=document_warnings,
            metadata={
                "ocr_enabled": enable_ocr,
                "ocr_languages": settings.ocr_languages,
                "ocr_dpi": settings.ocr_dpi,
                "min_digital_text_chars": settings.min_digital_text_chars,
                "digital_pages": sum(1 for page in pages if page.source == "digital"),
                "scanned_pages": sum(1 for page in pages if page.source == "ocr"),
                "mixed_pages": sum(1 for page in pages if page.source == "mixed"),
                "text_elements": sum(len(page.elements) for page in pages),
                "ambiguous_elements": sum(
                    1
                    for page in pages
                    for element in page.elements
                    if element.detected_language == "ambiguous"
                ),
            },
        )
        return layout
    finally:
        document.close()
