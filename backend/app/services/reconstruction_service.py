"""Layout-preserving PDF reconstruction.

The original PDF page is kept as the background: images, vector graphics,
tables, borders, logos and annotations stay in place.  Only successfully
translated text elements are removed and reinserted:

* digital text is removed with PyMuPDF redactions that leave images and line
  art untouched;
* raster (OCR) text is covered with a colour sampled from the surrounding
  page area, because image pixels cannot be selectively deleted;
* translated text is written with an embedded Unicode font (Nirmala UI by
  default for Devanagari) and is wrapped/shrunk/expanded to fit its original
  box.

Every compromise (font substitution, shrinkage, expansion, truncation,
overlap, raster inpainting) is reported as a warning instead of failing
silently.
"""

from __future__ import annotations

import logging
import math
import re
import statistics
import time
from dataclasses import dataclass, field

import pymupdf

from app.config import Settings, get_settings
from app.services.layout_service import (
    DocumentLayout,
    LayoutElement,
    LayoutPage,
)

logger = logging.getLogger(__name__)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_WHITESPACE_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

_ALIGN_VALUES = {"left": 0, "center": 1, "right": 2, "justify": 3}


class ReconstructionError(Exception):
    """Base class for reconstruction failures."""

    code = "reconstruction_failed"


class ReconstructionInputError(ReconstructionError):
    code = "invalid_reconstruction_input"


class ReconstructionOpenError(ReconstructionError):
    code = "pdf_open_failed"


class MissingFontError(ReconstructionError):
    code = "missing_nepali_font"


@dataclass
class FitResult:
    status: str
    rect: pymupdf.Rect
    font_size: float
    text: str
    truncated_chars: int = 0
    warnings: list[str] = field(default_factory=list)
    expanded: bool = False
    font_reduced: bool = False
    spacing_adjusted: bool = False
    shifted: bool = False
    truncated: bool = False


@dataclass
class PageReconstruction:
    page_number: int
    elements_translated: int = 0
    elements_inserted: int = 0
    elements_skipped: int = 0
    elements_expanded: int = 0
    elements_font_reduced: int = 0
    elements_spacing_adjusted: int = 0
    elements_shifted: int = 0
    elements_truncated: int = 0
    overlaps: int = 0
    images_before: int = 0
    images_after: int = 0
    drawings_before: int = 0
    drawings_after: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass
class ReconstructionResult:
    content: bytes
    page_count: int
    pages: list[PageReconstruction]
    warnings: list[str]
    elapsed_seconds: float
    output_size: int
    metadata: dict = field(default_factory=dict)

    @property
    def elements_inserted(self) -> int:
        return sum(page.elements_inserted for page in self.pages)

    @property
    def elements_skipped(self) -> int:
        return sum(page.elements_skipped for page in self.pages)


def _has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text or ""))


def _normalise_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    # Reflow hard-wrapped paragraph lines from the model, but keep deliberate
    # blank-line paragraph separators.
    lines = [line.strip() for line in text.split("\n")]
    cleaned: list[str] = []
    for line in lines:
        if line:
            cleaned.append(line)
        elif cleaned and cleaned[-1] != "":
            cleaned.append("")
    return "\n".join(cleaned).strip()


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _rgb_from_int(value: int) -> tuple[float, float, float]:
    try:
        r, g, b = pymupdf.sRGB_to_rgb(int(value))
    except Exception:  # pragma: no cover - defensive
        return (0.0, 0.0, 0.0)
    return (r / 255.0, g / 255.0, b / 255.0)


def _luminance(rgb: tuple[float, float, float]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _missing_glyphs(font: pymupdf.Font, text: str) -> list[str]:
    """Return characters the selected font cannot render.

    PyMuPDF silently substitutes a missing glyph, which can turn Devanagari or
    accented text into boxes.  Checking up front lets the warning list name the
    exact codepoints instead of hiding broken characters in the output.
    """
    missing: list[str] = []
    for char in sorted(set(text or "")):
        if char.isspace() or char in "\u200c\u200d\u00a0":
            continue
        try:
            if not font.has_glyph(ord(char)):
                missing.append(char)
        except Exception:  # pragma: no cover - font backend specific
            return []
    return missing


def _glyph_warnings(font: pymupdf.Font, text: str) -> list[str]:
    missing = _missing_glyphs(font, text)
    if not missing:
        return []
    preview = ", ".join(repr(char) for char in missing[:8])
    suffix = "\u2026" if len(missing) > 8 else ""
    return [
        f"[missing-glyph] The selected font has no glyph for: {preview}{suffix}. "
        "Those characters may render as boxes."
    ]


class _FontCatalog:
    """Caches PyMuPDF font objects and resolves script/style variants."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._cache: dict[tuple, pymupdf.Font] = {}
        self._fontfiles_seen: set[str] = set()

    def _load_file(self, path: str, bold: bool = False, italic: bool = False):
        key = ("file", path, bold, italic)
        if key not in self._cache:
            self._cache[key] = pymupdf.Font(
                fontfile=path,
                is_bold=1 if bold else 0,
                is_italic=1 if italic else 0,
                is_serif=0,
                embed=1,
            )
        return self._cache[key]

    def _load_base14(self, name: str) -> pymupdf.Font:
        key = ("base14", name)
        if key not in self._cache:
            self._cache[key] = pymupdf.Font(fontname=name)
        return self._cache[key]

    def has_nepali_font(self) -> bool:
        return bool(
            self.settings.nepali_font_path
            and self.settings.nepali_font_path not in {"", "none"}
        )

    def for_text(
        self, text: str, element: LayoutElement
    ) -> tuple[pymupdf.Font, str, list[str]]:
        """Return (font, label, warnings) for the translated text."""
        warnings: list[str] = []
        deva = _has_devanagari(text)
        bold = bool(getattr(element.font, "bold", False))
        italic = bool(getattr(element.font, "italic", False))

        if deva:
            if not self.has_nepali_font():
                raise MissingFontError(
                    "A Devanagari font is required to write the translated text, "
                    "but none was found. Set KACHUWA_NEPALI_FONT to a .ttf/.otf "
                    "file containing Devanagari glyphs (for example Nirmala UI "
                    "or Noto Sans Devanagari)."
                )
            path = self.settings.nepali_font_path
            if bold and self.settings.nepali_bold_font_path:
                path = self.settings.nepali_bold_font_path
            elif bold:
                warnings.append(
                    "Bold Devanagari text was rendered with the regular weight "
                    "because no bold Devanagari font is configured."
                )
            if italic:
                warnings.append(
                    "Italic Devanagari text was rendered upright because the "
                    "available Devanagari font has no italic variant."
                )
            font = self._load_file(path, bold=bold, italic=False)
            warnings.extend(_glyph_warnings(font, text))
            return font, "devanagari", warnings

        if self.settings.latin_font_path:
            font = self._load_file(
                self.settings.latin_font_path, bold=bold, italic=italic
            )
            warnings.extend(_glyph_warnings(font, text))
            return font, "latin-custom", warnings

        name = "hebi" if bold and italic else "hebo" if bold else "heit" if italic else "helv"
        font = self._load_base14(name)
        warnings.extend(_glyph_warnings(font, text))
        return font, f"base14-{name}", warnings


class _PageRaster:
    """Lazily rendered page bitmap used to sample OCR background colours."""

    def __init__(self, page: pymupdf.Page, dpi: int = 120) -> None:
        self.page = page
        self.zoom = dpi / 72.0
        self.pixmap = page.get_pixmap(dpi=dpi, alpha=False)
        from PIL import Image

        self.image = Image.frombytes(
            "RGB", (self.pixmap.width, self.pixmap.height), self.pixmap.samples
        )
        self.rotation_matrix = page.rotation_matrix if page.rotation else None

    def sample_background(
        self, bbox: tuple[float, float, float, float]
    ) -> tuple[float, float, float]:
        rect = pymupdf.Rect(bbox)
        if self.rotation_matrix is not None:
            rect = rect * self.rotation_matrix
        x0 = int(math.floor(rect.x0 * self.zoom))
        y0 = int(math.floor(rect.y0 * self.zoom))
        x1 = int(math.ceil(rect.x1 * self.zoom))
        y1 = int(math.ceil(rect.y1 * self.zoom))
        width, height = self.image.size
        x0 = max(1, min(width - 2, x0))
        y0 = max(1, min(height - 2, y0))
        x1 = max(x0 + 1, min(width - 1, x1))
        y1 = max(y0 + 1, min(height - 1, y1))

        band = max(2, min(12, int((y1 - y0) * 0.35)))
        samples: list[tuple[int, int, int]] = []

        def add_row(y: int) -> None:
            if y < 0 or y >= height:
                return
            step = max(1, (x1 - x0) // 64)
            for x in range(x0, x1, step):
                if 0 <= x < width:
                    samples.append(self.image.getpixel((x, y)))

        def add_column(x: int) -> None:
            if x < 0 or x >= width:
                return
            step = max(1, (y1 - y0) // 64)
            for y in range(y0, y1, step):
                if 0 <= y < height:
                    samples.append(self.image.getpixel((x, y)))

        for offset in range(1, band + 1):
            add_row(y0 - offset)
            add_row(y1 + offset)
            add_column(x0 - offset)
            add_column(x1 + offset)

        if not samples:
            return (1.0, 1.0, 1.0)

        # Ignore near-black text antialiasing at the border.  Keep the
        # remaining pixels so dark scanned backgrounds stay dark.
        candidates = [
            pixel
            for pixel in samples
            if sum(pixel) / 3.0 >= 32.0
        ] or samples
        red = statistics.median(pixel[0] for pixel in candidates) / 255.0
        green = statistics.median(pixel[1] for pixel in candidates) / 255.0
        blue = statistics.median(pixel[2] for pixel in candidates) / 255.0
        return (red, green, blue)


def _rect_intersection(
    first: pymupdf.Rect, second: pymupdf.Rect
) -> float:
    x0 = max(first.x0, second.x0)
    y0 = max(first.y0, second.y0)
    x1 = min(first.x1, second.x1)
    y1 = min(first.y1, second.y1)
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _is_probable_visual_text(
    element: LayoutElement,
    peers: list[LayoutElement],
    fill: tuple[float, float, float],
) -> bool:
    """Heuristically protect short text inside colourful, isolated graphics.

    OCR cannot say whether a word belongs to a logo, stamp or a normal
    heading.  Short text on a saturated background that is visually isolated
    from the surrounding text is treated as part of a graphic and left
    untouched, with a warning.
    """
    text = (element.content or "").strip()
    if not text or len(text) > 20 or len(text.split()) > 3:
        return False
    saturation = max(fill) - min(fill)
    if saturation < 0.12:
        return False

    box = pymupdf.Rect(element.bbox)
    height = max(1.0, box.height)
    for other in peers:
        if other is element or other.source != "ocr":
            continue
        other_box = pymupdf.Rect(other.bbox)
        vertical_gap = max(
            0.0, max(box.y0, other_box.y0) - min(box.y1, other_box.y1)
        )
        horizontal_gap = max(
            0.0, max(box.x0, other_box.x0) - min(box.x1, other_box.x1)
        )
        if vertical_gap <= max(4.0 * height, 30.0) and horizontal_gap <= max(
            3.0 * box.width, 60.0
        ):
            return False
    return True


def _bbox_str(rect: pymupdf.Rect) -> str:
    return (
        f"({rect.x0:.1f}, {rect.y0:.1f}, "
        f"{rect.x1:.1f}, {rect.y1:.1f})"
    )


def _vertical_drawing_bounds(
    page: pymupdf.Page, base: pymupdf.Rect
) -> list[float]:
    """Return x positions of thin vertical rules crossing the element band.

    Tables are normally drawn as a set of horizontal and vertical rules.  Using
    the nearest vertical rules as expansion limits lets a translated table cell
    grow inside its own column instead of spilling into the next one.
    """
    bounds: list[float] = []
    try:
        drawings = page.get_drawings()
    except Exception:  # pragma: no cover - defensive
        return bounds
    for drawing in drawings:
        rect = pymupdf.Rect(drawing.get("rect", (0, 0, 0, 0)))
        # Axes-aligned line drawings have a zero-width or zero-height rect,
        # which PyMuPDF reports as "empty"; inspect their items instead of
        # discarding the vertical rules that delimit table columns.
        if rect.width <= 3.0 and rect.height >= 4.0:
            if rect.y1 >= base.y0 + 0.5 and rect.y0 <= base.y1 - 0.5:
                bounds.append((rect.x0 + rect.x1) / 2.0)
            continue
        for item in drawing.get("items", []):
            if not item or item[0] != "l":
                continue
            start, end = item[1], item[2]
            if abs(float(start.x) - float(end.x)) > 1.0:
                continue
            if max(start.y, end.y) < base.y0 or min(start.y, end.y) > base.y1:
                continue
            bounds.append((float(start.x) + float(end.x)) / 2.0)
    return sorted({round(value, 2) for value in bounds})


def _horizontal_limits(
    page: pymupdf.Page,
    element: LayoutElement,
    elements: list[LayoutElement],
    text_limits: tuple[float, float],
    image_rects: list[pymupdf.Rect] | None = None,
) -> tuple[float, float]:
    """Largest x range available without crossing a column or neighbour."""
    base = pymupdf.Rect(element.bbox)
    left = max(float(text_limits[0]), float(page.mediabox.x0) + 2.0)
    right = min(float(text_limits[1]), float(page.mediabox.x1) - 2.0)

    for boundary in _vertical_drawing_bounds(page, base):
        if boundary <= base.x0 + 0.5:
            left = max(left, boundary + 1.0)
        elif boundary >= base.x1 - 0.5:
            right = min(right, boundary - 1.0)

    broad_obstacles: list[pymupdf.Rect] = [
        pymupdf.Rect(other.bbox) for other in elements if other is not element
    ]
    broad_obstacles.extend(image_rects or [])
    for other_rect in broad_obstacles:
        if other_rect.is_empty:
            continue
        overlap = min(base.y1, other_rect.y1) - max(base.y0, other_rect.y0)
        if overlap < min(base.height, other_rect.height) * 0.35:
            continue
        if other_rect.x1 <= base.x0 + 0.5:
            left = max(left, float(other_rect.x1) + 1.0)
        elif other_rect.x0 >= base.x1 - 0.5:
            right = min(right, float(other_rect.x0) - 1.0)

    return min(left, float(base.x0)), max(right, float(base.x1))


def _vertical_limits(
    page: pymupdf.Page,
    element: LayoutElement,
    elements: list[LayoutElement],
    x_range: tuple[float, float],
    horizontal_rules: list[pymupdf.Rect] | None = None,
    image_rects: list[pymupdf.Rect] | None = None,
) -> tuple[float, float]:
    """Nearest free vertical space above and below the element.

    Text neighbours are not the only obstacles: table rules and images must
    also stop a paragraph from spilling into another row or over a logo.  They
    are passed in because scanning the page for each element is expensive.
    """
    base = pymupdf.Rect(element.bbox)
    top = float(page.mediabox.y0) + 2.0
    bottom = float(page.mediabox.y1) - 2.0

    def x_overlaps(rect: pymupdf.Rect) -> bool:
        return (
            min(x_range[1], rect.x1) - max(x_range[0], rect.x0) > 1.0
        )

    for other in elements:
        if other is element:
            continue
        other_rect = pymupdf.Rect(other.bbox)
        if other_rect.is_empty or not x_overlaps(other_rect):
            continue
        if other_rect.y1 <= base.y0 + 0.5:
            top = max(top, float(other_rect.y1) + 1.0)
        elif other_rect.y0 >= base.y1 - 0.5:
            # Keep a hairline gap; the next element's ink starts at y0.
            bottom = min(bottom, float(other_rect.y0) - 0.5)

    for rect in horizontal_rules or []:
        if rect.is_empty or not x_overlaps(rect):
            continue
        if rect.y1 <= base.y0 + 0.5:
            top = max(top, float(rect.y1) + 0.25)
        elif rect.y0 >= base.y1 - 0.5:
            bottom = min(bottom, float(rect.y0) - 0.25)

    for rect in image_rects or []:
        if rect.is_empty or not x_overlaps(rect):
            continue
        if rect.y1 <= base.y0 + 0.5:
            top = max(top, float(rect.y1) + 1.0)
        elif rect.y0 >= base.y1 - 0.5:
            bottom = min(bottom, float(rect.y0) - 1.0)

    if element.source == "ocr":
        # Raster text sits on an image.  Expanding it arbitrarily far would
        # write over photos/logos that OCR did not classify as text.
        short = len((element.content or "").strip()) <= 8
        extra = max(base.height * (0.8 if short else 1.4), 10.0)
        bottom = min(bottom, float(base.y1) + extra)
        top = max(top, float(base.y0))

    return min(top, float(base.y0)), max(bottom, float(base.y1))


def _horizontal_candidate(
    base: pymupdf.Rect,
    align: int,
    left: float,
    right: float,
) -> pymupdf.Rect:
    """Widen a box while keeping the original alignment anchor."""
    rect = pymupdf.Rect(base)
    if align == 1:  # centre: grow symmetrically so the centre stays put
        delta = min(float(base.x0) - left, right - float(base.x1))
        if delta > 0.5:
            rect.x0 = float(base.x0) - delta
            rect.x1 = float(base.x1) + delta
    elif align == 2:  # right aligned: grow left
        if float(base.x0) - left > 0.5:
            rect.x0 = left
    else:  # left / justify: grow right
        if right - float(base.x1) > 0.5:
            rect.x1 = right
    return rect


def _dedupe_rects(rects: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    unique: list[pymupdf.Rect] = []
    for rect in rects:
        if rect.is_empty or rect.width < 1.0 or rect.height < 1.0:
            continue
        if any(
            abs(rect.x0 - existing.x0) < 0.2
            and abs(rect.y0 - existing.y0) < 0.2
            and abs(rect.x1 - existing.x1) < 0.2
            and abs(rect.y1 - existing.y1) < 0.2
            for existing in unique
        ):
            continue
        unique.append(rect)
    return unique


def _preferred_lineheight(element: LayoutElement, fallback: float) -> float:
    """Recover the original baseline pitch as a line-height multiplier.

    ``fill_textbox`` expects the pitch as a multiple of the font size.  When
    the source has a single line there is nothing to measure, so fall back to
    the font's own ascent/descent instead of an artificially tight value that
    would make wrapped Devanagari lines collide.
    """
    lines = getattr(element, "lines", None) or []
    size = float(getattr(element.font, "size", 0.0) or 0.0)
    if len(lines) < 2 or size <= 0:
        return fallback
    tops = sorted(float(line.bbox[1]) for line in lines)
    pitches = [
        second - first
        for first, second in zip(tops, tops[1:])
        if second - first > 1.0
    ]
    if not pitches:
        return fallback
    # The source PDF's own pitch is the most faithful value; the compact
    # candidate below is what allows a little extra capacity without changing
    # the font size.
    measured = statistics.median(pitches) / size
    return _clamp(measured, 1.0, 1.6)


def _safe_fill_textbox(
    writer: pymupdf.TextWriter,
    rect: pymupdf.Rect,
    text: str,
    font: pymupdf.Font,
    fontsize: float,
    align: int,
    lineheight: float = 1.0,
    page_x0: float = 0.0,
):
    """``fill_textbox`` raises for boxes too small to start a line; treat that
    as "does not fit" instead of aborting the whole reconstruction.

    PyMuPDF starts text ``fontsize * 0.2`` inside the left edge.  Shifting the
    fill rectangle left by the same amount makes left-aligned text start at the
    original x coordinate again without changing the usable line width.
    """
    tolerance = fontsize * 0.2
    fill_rect = pymupdf.Rect(
        max(float(page_x0), float(rect.x0) - tolerance),
        float(rect.y0),
        float(rect.x1),
        float(rect.y1),
    )
    if fill_rect.is_empty or fill_rect.width < 1.0 or fill_rect.height < 1.0:
        return ["__does_not_fit__"]
    try:
        return writer.fill_textbox(
            fill_rect,
            text,
            font=font,
            fontsize=fontsize,
            align=align,
            lineheight=lineheight,
        )
    except (ValueError, RuntimeError):
        return ["__does_not_fit__"]


def _inserted_text_bbox(
    page: pymupdf.Page, clip: pymupdf.Rect
) -> pymupdf.Rect | None:
    """Return the visible text bbox inside ``clip`` after a text insertion.

    ``TextWriter.text_rect`` uses font/glyph bounding boxes, which for some
    Devanagari fonts are much wider than the rendered advance width, and the
    rawdict per-character boxes equal the full line box.  Reading back the
    span line boxes clips them to the space actually allowed, which is good
    enough for warning and overlap reporting.
    Coordinates from ``get_text`` are only directly comparable on unrotated
    pages, so callers fall back to the candidate box when rotation is active.
    """
    clip = pymupdf.Rect(clip)
    if page.rotation:
        return None
    try:
        data = page.get_text("dict", clip=clip)
    except Exception:  # pragma: no cover - defensive
        return None
    # A candidate box can graze text inserted for a neighbour.  Keep spans
    # that mostly lie inside the space we allowed; a strict containment test
    # would reject our own line when the font's line box extends a few points
    # below the candidate, and then we would fall back to the over-wide
    # TextWriter box we are trying to avoid.
    boxes: list[pymupdf.Rect] = []
    for block in data.get("blocks", []):
        if block.get("type") not in (0, None):
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if not (span.get("text") or "").strip():
                    continue
                box = pymupdf.Rect(span.get("bbox", (0, 0, 0, 0)))
                if box.is_empty:
                    continue
                intersection = box & clip
                if (
                    intersection.is_empty
                    or intersection.width < 1.0
                    or intersection.height < 1.0
                ):
                    continue
                area = max(1.0, box.width * box.height)
                if (intersection.width * intersection.height) / area >= 0.5:
                    boxes.append(box)
    if not boxes:
        return None
    union = pymupdf.Rect(boxes[0])
    for box in boxes[1:]:
        union |= box
    return union


def _fit_text(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    text: str,
    font: pymupdf.Font,
    settings: Settings,
    original_size: float,
    align: int,
    color: tuple[float, float, float],
    element: LayoutElement,
    elements: list[LayoutElement],
    text_limits: tuple[float, float],
    horizontal_rules: list[pymupdf.Rect] | None = None,
    image_rects: list[pymupdf.Rect] | None = None,
) -> FitResult:
    """Insert text while preserving the original font size wherever possible.

    Compromises are attempted in descending fidelity:

    1. original size and original line spacing in the original box;
    2. the same size after widening/extending the box into free space;
    3. a tighter line height at the same size;
    4. small then larger font reductions;
    5. an explicit truncation warning as the final fallback.

    The font size is the outer loop, so the engine never shrinks text to fit a
    smaller box while a larger neighbouring box would have kept the original
    size.
    """
    warnings: list[str] = []
    page_rect = pymupdf.Rect(page.mediabox)
    original_rect = pymupdf.Rect(rect) & page_rect
    if original_rect.is_empty:
        return FitResult(
            status="skipped",
            rect=original_rect,
            font_size=original_size,
            text=text,
            warnings=[
                "[unresolved] The element has an empty or off-page bounding box."
            ],
        )

    original_size = _clamp(float(original_size or 11.0), 2.0, 400.0)
    min_size = max(
        float(settings.reconstruction_min_font_size),
        original_size * float(settings.reconstruction_min_font_scale),
    )
    min_size = min(min_size, original_size)
    size_step = max(0.5, (original_size - min_size) / 12.0)
    sizes: list[float] = []
    size = original_size
    while size > min_size + 0.01:
        sizes.append(round(size, 2))
        size -= size_step
    sizes.append(round(min_size, 2))

    left, right = _horizontal_limits(
        page, element, elements, text_limits, image_rects=image_rects
    )
    horizontal = _horizontal_candidate(original_rect, align, left, right)
    top, bottom = _vertical_limits(
        page,
        element,
        elements,
        (horizontal.x0, horizontal.x1),
        horizontal_rules=horizontal_rules,
        image_rects=image_rects,
    )

    candidates = _dedupe_rects(
        [
            pymupdf.Rect(original_rect),
            horizontal,
            pymupdf.Rect(
                original_rect.x0,
                original_rect.y0,
                original_rect.x1,
                bottom,
            ),
            pymupdf.Rect(
                horizontal.x0,
                original_rect.y0,
                horizontal.x1,
                bottom,
            ),
        ]
    )
    if top < original_rect.y0 - 0.5:
        # Shift only as far as needed to unlock a little extra height: moving
        # a heading to the top of the page would preserve the font size but
        # destroy the layout, which is the opposite of the goal here.
        max_shift = max(original_rect.height * 0.5, 12.0)
        shift = min(original_rect.y0 - top, max_shift)
        shifted = pymupdf.Rect(
            horizontal.x0,
            original_rect.y0 - shift,
            horizontal.x1,
            bottom,
        )
        if shifted.height > original_rect.height + 1.0:
            candidates.append(shifted)
    candidates = _dedupe_rects(candidates)

    natural_lineheight = _clamp(abs(font.ascender - font.descender), 1.0, 1.6)
    preferred_lineheight = _preferred_lineheight(element, natural_lineheight)
    compact_lineheight = max(1.05, natural_lineheight - 0.12)
    lineheights: list[float] = [round(preferred_lineheight, 3)]
    if compact_lineheight < preferred_lineheight - 0.02:
        lineheights.append(round(compact_lineheight, 3))

    words = [word for word in text.split() if word]
    writer_rect = pymupdf.Rect(page.mediabox)
    for candidate_size in sizes:
        font_reduced = candidate_size < original_size - 0.05
        for lineheight in lineheights:
            spacing_adjusted = lineheight < preferred_lineheight - 0.02
            for candidate in candidates:
                writer = pymupdf.TextWriter(writer_rect)
                leftover = _safe_fill_textbox(
                    writer,
                    candidate,
                    text,
                    font,
                    candidate_size,
                    align,
                    lineheight,
                    page_x0=float(page_rect.x0),
                )
                if leftover:
                    continue

                # A word that is a hair wider than the box is split mid-word.
                # A tiny font reduction that keeps whole words together reads
                # better than a broken grapheme cluster, so prefer that unless
                # the minimum size has already been reached.
                tolerance = candidate_size * 0.2
                fill_x0 = max(float(page_rect.x0), float(candidate.x0) - tolerance)
                available = float(candidate.x1) - fill_x0 - tolerance
                if words and candidate_size > min_size + 0.01:
                    widest = max(
                        font.text_length(word, fontsize=candidate_size)
                        for word in words
                    )
                    if widest > available + 0.1:
                        # Avoiding the split would need this size.  Prefer a
                        # font reduction down to the configured minimum over
                        # breaking a word (and potentially a Devanagari
                        # grapheme cluster) across lines.
                        needed = candidate_size * available / widest
                        if needed >= min_size - 0.01:
                            continue

                # fill_textbox counts baselines, so the descenders of the last
                # line can silently cross a table rule or the next element.
                # Reject those attempts and let the engine shrink/wrap instead.
                descender = max(0.0, -float(font.descender))
                ink_bottom = float(writer.last_point.y) + descender * candidate_size
                if ink_bottom > bottom + 0.25:
                    continue

                writer.write_text(page, color=color, opacity=1, overlay=True)

                # The candidate rectangle is only the available space.  Report
                # and compare the actual text box, otherwise a tall empty box
                # would look like a layout change and create false overlaps.
                actual = _inserted_text_bbox(page, candidate)
                if actual is None:
                    # Rotated pages and exotic fonts: TextWriter's text_rect
                    # can be wider than the visible glyphs, so clip it to the
                    # space we actually allowed instead of over-reporting.
                    actual = pymupdf.Rect(writer.text_rect) & candidate
                actual = actual & page_rect
                if actual.is_empty or actual.width < 1.0 or actual.height < 1.0:
                    actual = pymupdf.Rect(candidate)

                # Different scripts have different line-box heights: a 11.3 pt
                # Latin line box is ~12.5 pt tall while the same Nirmala line
                # is ~15 pt tall.  Treating that metric difference as a layout
                # change would flood the report with false expansions, so only
                # count growth larger than a fraction of the font size.
                width_tolerance = max(2.0, candidate_size * 0.25)
                height_tolerance = max(2.5, candidate_size * 0.30)
                horizontal_growth = actual.width - original_rect.width
                vertical_growth = actual.height - original_rect.height
                shift_up = original_rect.y0 - actual.y0
                x_shift = abs(actual.x0 - original_rect.x0)
                expanded = (
                    horizontal_growth > width_tolerance
                    or vertical_growth > height_tolerance
                    or shift_up > 0.5
                    or x_shift > width_tolerance
                )
                was_shifted = shift_up > 0.5

                if expanded:
                    changes: list[str] = []
                    if horizontal_growth > width_tolerance:
                        changes.append(
                            f"widened by "
                            f"{horizontal_growth:.1f} pt"
                        )
                    if was_shifted:
                        changes.append(
                            f"shifted up by "
                            f"{shift_up:.1f} pt"
                        )
                    if vertical_growth > height_tolerance:
                        downward = actual.y1 - original_rect.y1
                        if downward > 0.5:
                            changes.append(
                                f"extended downwards by "
                                f"{downward:.1f} pt"
                            )
                        else:
                            changes.append(
                                f"height increased by "
                                f"{vertical_growth:.1f} pt"
                            )
                    warnings.append(
                        f"[layout-expanded] Text box expanded from "
                        f"{_bbox_str(original_rect)} to "
                        f"{_bbox_str(actual)} "
                        f"({', '.join(changes) or 'adjusted'}) at "
                        f"{candidate_size:.1f} pt (original "
                        f"{original_size:.1f} pt). Reason: the translated text "
                        "needed more space than the original box."
                    )
                if spacing_adjusted:
                    warnings.append(
                        f"[spacing-adjusted] Line spacing reduced from "
                        f"{preferred_lineheight:.2f} to {lineheight:.2f} at "
                        f"{candidate_size:.1f} pt (original "
                        f"{original_size:.1f} pt) to avoid shrinking the text. "
                        f"Bounding box {_bbox_str(original_rect)} to "
                        f"{_bbox_str(actual)}. Reason: the translated text "
                        "needed more vertical room at the original font size."
                    )
                if font_reduced:
                    ratio = candidate_size / original_size
                    category = (
                        "minor-shrink" if ratio >= 0.85 else "significant-shrink"
                    )
                    warnings.append(
                        f"[{category}] Font size reduced from "
                        f"{original_size:.1f} pt to {candidate_size:.1f} pt "
                        f"({ratio * 100:.0f}% of original) after wrapping and "
                        f"box expansion. Original bbox "
                        f"{_bbox_str(original_rect)}; adjusted bbox "
                        f"{_bbox_str(actual)}. Reason: the translated text "
                        "did not fit the original box."
                    )
                return FitResult(
                    status="inserted",
                    rect=actual,
                    font_size=candidate_size,
                    text=text,
                    warnings=warnings,
                    expanded=expanded,
                    font_reduced=font_reduced,
                    spacing_adjusted=spacing_adjusted,
                    shifted=was_shifted,
                )

    # Everything failed: truncate at the largest box and minimum size, but say
    # so explicitly.  The full translation stays in the layout JSON and in the
    # translated-text export.
    target = max(candidates, key=lambda candidate: candidate.width * candidate.height)
    truncated = _truncate_to_fit(
        page, target, text, font, min_size, align, color
    )
    if truncated is None:
        warnings.append(
            f"[unresolved] Translated text could not be placed at the minimum "
            f"font size {min_size:.1f} pt inside {_bbox_str(target)} "
            f"(original bbox {_bbox_str(original_rect)}, original font size "
            f"{original_size:.1f} pt). Reason: the translated text is larger "
            "than the free space allowed by neighbours, table rules, images "
            "and page margins. The element was left untranslated; the full "
            "translation is preserved in the layout JSON and translated-text "
            "output."
        )
        return FitResult(
            status="skipped",
            rect=target,
            font_size=min_size,
            text="",
            warnings=warnings,
            font_reduced=True,
            truncated=True,
        )

    fitted_text, removed = truncated
    warnings.append(
        f"[unresolved] Translated text did not fit at the minimum font size "
        f"{min_size:.1f} pt inside {_bbox_str(target)} "
        f"(original bbox {_bbox_str(original_rect)}, original font size "
        f"{original_size:.1f} pt). {removed} character(s) were truncated and "
        "an ellipsis was added. Reason: the translated text is larger than the "
        "free space allowed by neighbours, table rules, images and page "
        "margins. The full translation is preserved in the layout JSON and "
        "translated-text output."
    )
    warnings.append(
        f"[significant-shrink] Font size reduced from {original_size:.1f} pt "
        f"to {min_size:.1f} pt to make the translation fit. Original bbox "
        f"{_bbox_str(original_rect)}; adjusted bbox {_bbox_str(target)}. "
        "Reason: the translated text did not fit the original box at an "
        "acceptable font size."
    )
    return FitResult(
        status="truncated",
        rect=target,
        font_size=min_size,
        text=fitted_text,
        truncated_chars=removed,
        warnings=warnings,
        expanded=(
            target.width > original_rect.width + 0.5
            or target.height > original_rect.height + 0.5
            or abs(target.y0 - original_rect.y0) > 0.5
        ),
        font_reduced=True,
        shifted=target.y0 < original_rect.y0 - 0.5,
        truncated=True,
    )


def _truncate_to_fit(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    text: str,
    font: pymupdf.Font,
    font_size: float,
    align: int,
    color: tuple[float, float, float],
) -> tuple[str, int] | None:
    """Return the longest word-boundary prefix that fits with an ellipsis."""
    tokens = text.split()
    if not tokens:
        return None
    writer_rect = pymupdf.Rect(page.mediabox)

    def fits(candidate: str) -> bool:
        writer = pymupdf.TextWriter(writer_rect)
        leftover = _safe_fill_textbox(
            writer,
            rect,
            candidate,
            font,
            font_size,
            align,
            page_x0=float(page.mediabox.x0),
        )
        return not leftover

    if not fits("\u2026"):
        return None

    low, high = 0, len(tokens)
    best = 0
    while low <= high:
        mid = (low + high) // 2
        candidate = " ".join(tokens[:mid]).strip()
        candidate = f"{candidate} \u2026".strip() if candidate else "\u2026"
        if fits(candidate):
            best = mid
            low = mid + 1
        else:
            high = mid - 1

    if best == 0:
        candidate = "\u2026"
    else:
        candidate = " ".join(tokens[:best]).strip() + " \u2026"

    writer = pymupdf.TextWriter(writer_rect)
    leftover = _safe_fill_textbox(
        writer,
        rect,
        candidate,
        font,
        font_size,
        align,
        page_x0=float(page.mediabox.x0),
    )
    if leftover:
        return None
    writer.write_text(page, color=color, opacity=1, overlay=True)
    removed = max(0, len(text) - len(candidate))
    return candidate, removed


def _digital_redaction_rects(element: LayoutElement) -> list[pymupdf.Rect]:
    rects: list[pymupdf.Rect] = []
    if element.spans:
        for span in element.spans:
            rect = pymupdf.Rect(span.bbox)
            if not rect.is_empty:
                rects.append(rect)
    if not rects and not pymupdf.Rect(element.bbox).is_empty:
        rects.append(pymupdf.Rect(element.bbox))
    return rects


def _expand_rect(rect: pymupdf.Rect, padding: float) -> pymupdf.Rect:
    rect = pymupdf.Rect(rect)
    rect.x0 -= padding
    rect.y0 -= padding
    rect.x1 += padding
    rect.y1 += padding
    return rect


def _drawings_intersect(
    page: pymupdf.Page, rect: pymupdf.Rect
) -> bool:
    try:
        for drawing in page.get_drawings():
            if _rect_intersection(pymupdf.Rect(drawing["rect"]), rect) > 1.0:
                return True
    except Exception:  # pragma: no cover - defensive
        return False
    return False


def _element_is_translatable(element: LayoutElement) -> bool:
    if element.translation_status != "success":
        return False
    translated = _normalise_text(element.translated_text or "")
    original = _normalise_text(element.content or "")
    if not translated:
        return False
    if translated == original:
        return False
    return True


def _page_elements(layout_page: LayoutPage) -> list[LayoutElement]:
    return [
        element
        for element in layout_page.elements
        if _element_is_translatable(element)
    ]


def reconstruct_document(
    pdf_content: bytes,
    layout: DocumentLayout,
    settings: Settings | None = None,
    progress=None,
) -> ReconstructionResult:
    """Rebuild ``pdf_content`` with translated text while preserving layout."""
    started = time.perf_counter()
    settings = settings or get_settings()

    if not pdf_content:
        raise ReconstructionInputError("The uploaded PDF is empty.")
    try:
        document = pymupdf.open(stream=pdf_content, filetype="pdf")
    except Exception as exc:
        raise ReconstructionOpenError(
            "Could not open the PDF for reconstruction. The file may be corrupt."
        ) from exc

    try:
        if document.needs_pass:
            raise ReconstructionInputError(
                "The PDF is password-protected and cannot be reconstructed."
            )
        if document.page_count != layout.total_pages:
            raise ReconstructionInputError(
                f"Layout/page mismatch: the layout has {layout.total_pages} page(s) "
                f"but the PDF has {document.page_count}."
            )

        # Fail early with a clear message if Nepali output is required but no
        # Devanagari font is available.
        catalog = _FontCatalog(settings)
        translated_elements = [
            element
            for page in layout.pages
            for element in _page_elements(page)
        ]
        if any(_has_devanagari(e.translated_text or "") for e in translated_elements):
            if not catalog.has_nepali_font():
                raise MissingFontError(
                    "The translation contains Devanagari text, but no Devanagari "
                    "font was found. Install Nirmala UI or set "
                    "KACHUWA_NEPALI_FONT to a suitable .ttf/.otf file."
                )

        page_results: list[PageReconstruction] = []
        document_warnings: list[str] = []

        for index, layout_page in enumerate(layout.pages):
            page = document.load_page(index)
            result = PageReconstruction(page_number=layout_page.page_number)
            page_warnings = result.warnings

            original_rotation = page.rotation
            original_mediabox = pymupdf.Rect(page.mediabox)
            if abs(original_mediabox.width - layout_page.width) > 2.0 or abs(
                original_mediabox.height - layout_page.height
            ) > 2.0:
                page_warnings.append(
                    "The page dimensions differ from the analysed layout by more "
                    "than 2 pt; text positions may be slightly offset."
                )

            image_rects: list[pymupdf.Rect] = []
            horizontal_rules: list[pymupdf.Rect] = []
            try:
                image_infos = page.get_image_info()
                result.images_before = len(image_infos)
                image_rects = [
                    pymupdf.Rect(info["bbox"])
                    for info in image_infos
                    if info.get("bbox")
                ]
                drawings_before = page.get_drawings()
                result.drawings_before = len(drawings_before)
                drawing_signatures_before = {
                    (
                        round(float(drawing["rect"].x0), 1),
                        round(float(drawing["rect"].y0), 1),
                        round(float(drawing["rect"].x1), 1),
                        round(float(drawing["rect"].y1), 1),
                    )
                    for drawing in drawings_before
                }
                for drawing in drawings_before:
                    drawing_rect = pymupdf.Rect(
                        drawing.get("rect", (0, 0, 0, 0))
                    )
                    if (
                        not drawing_rect.is_empty
                        and drawing_rect.height <= 3.0
                        and drawing_rect.width >= 4.0
                    ):
                        horizontal_rules.append(drawing_rect)
                    for item in drawing.get("items", []):
                        if not item or item[0] != "l":
                            continue
                        start, end = item[1], item[2]
                        if abs(float(start.y) - float(end.y)) > 1.0:
                            continue
                        if abs(float(start.x) - float(end.x)) < 4.0:
                            continue
                        horizontal_rules.append(
                            pymupdf.Rect(
                                min(float(start.x), float(end.x)),
                                float(start.y) - 0.5,
                                max(float(start.x), float(end.x)),
                                float(end.y) + 0.5,
                            )
                        )
            except Exception:  # pragma: no cover - defensive
                drawing_signatures_before = set()
                image_rects = []
                horizontal_rules = []

            elements = _page_elements(layout_page)
            result.elements_translated = len(elements)
            if not elements:
                result.images_after = result.images_before
                result.drawings_after = result.drawings_before
                page_results.append(result)
                if progress:
                    progress(index + 1, document.page_count, "reconstructing")
                continue

            if original_rotation:
                # PyMuPDF text writers place content relative to the rotated
                # page rectangle. Layout coordinates are unrotated media-box
                # points, so reconstruct in that coordinate space and restore
                # the page's viewing rotation after text placement.
                page.set_rotation(0)

            ocr_elements = [e for e in elements if e.source == "ocr"]
            digital_elements = [e for e in elements if e.source != "ocr"]

            raster: _PageRaster | None = None
            if ocr_elements:
                try:
                    raster = _PageRaster(page)
                except Exception as exc:
                    page_warnings.append(
                        f"Could not sample OCR background colours: {exc}"
                    )

            # Protect short text embedded in colourful, isolated graphics
            # (logos, stamps, badges).  OCR cannot classify these as images, so
            # leave their pixels untouched rather than writing over them.
            visual_ids: set[str] = set()
            if raster is not None:
                for element in ocr_elements:
                    fill = raster.sample_background(element.bbox)
                    if _is_probable_visual_text(
                        element, layout_page.elements, fill
                    ):
                        visual_ids.add(element.id)
                        result.elements_skipped += 1
                        page_warnings.append(
                            f"Element {element.id} ({element.content!r}) appears to "
                            "be part of a logo, stamp or coloured graphic and was "
                            "left unchanged to preserve the original visual."
                        )
            if visual_ids:
                elements = [e for e in elements if e.id not in visual_ids]
                ocr_elements = [
                    e for e in ocr_elements if e.id not in visual_ids
                ]

            # --- 1. Remove digital text only (images/vector art untouched) ---
            if digital_elements:
                for element in digital_elements:
                    for rect in _digital_redaction_rects(element):
                        clipped = _expand_rect(rect, 0.5) & page.mediabox
                        if clipped.is_empty:
                            continue
                        page.add_redact_annot(clipped, fill=None, cross_out=False)
                try:
                    page.apply_redactions(
                        images=pymupdf.PDF_REDACT_IMAGE_NONE,
                        graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                        text=pymupdf.PDF_REDACT_TEXT_REMOVE,
                    )
                except Exception as exc:
                    page_warnings.append(
                        f"Digital text redaction failed: {exc}. The original text "
                        "may remain visible."
                    )

            # --- 2. Cover raster text with a sampled background colour --------
            if ocr_elements:
                for element in ocr_elements:
                    box = pymupdf.Rect(element.bbox)
                    if box.is_empty:
                        continue
                    fill = (
                        raster.sample_background(element.bbox)
                        if raster is not None
                        else (1.0, 1.0, 1.0)
                    )
                    if _drawings_intersect(page, box):
                        page_warnings.append(
                            f"Element {element.id}: a vector drawing crosses the "
                            "OCR text area; covering the raster text may also "
                            "cover part of that line."
                        )
                    clipped = _expand_rect(box, 1.0) & page.mediabox
                    if clipped.is_empty:
                        continue
                    page.add_redact_annot(
                        clipped, fill=fill, cross_out=False
                    )
                try:
                    page.apply_redactions(
                        images=pymupdf.PDF_REDACT_IMAGE_PIXELS,
                        graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                        text=pymupdf.PDF_REDACT_TEXT_REMOVE,
                    )
                    page_warnings.append(
                        "Raster (OCR) text pixels were covered with a sampled "
                        "background colour; the rest of the page image was kept."
                    )
                except Exception as exc:
                    page_warnings.append(
                        f"Raster text covering failed: {exc}. Original OCR text "
                        "may remain visible."
                    )

            # --- 3. Insert translated text ------------------------------------
            # Available text margins for this page, used to widen headings and
            # short labels without running into the page's whitespace.
            visual_elements = [
                element
                for element in layout_page.elements
                if (element.content or "").strip()
            ]
            if visual_elements:
                text_limits = (
                    min(
                        pymupdf.Rect(element.bbox).x0
                        for element in visual_elements
                    ),
                    max(
                        pymupdf.Rect(element.bbox).x1
                        for element in visual_elements
                    ),
                )
            else:
                text_limits = (
                    float(page.mediabox.x0),
                    float(page.mediabox.x1),
                )

            inserted_rects: list[tuple[str, pymupdf.Rect]] = []
            fit_results: list[tuple[str, FitResult]] = []
            for element in elements:
                text = _normalise_text(element.translated_text or "")
                if not text:
                    result.elements_skipped += 1
                    continue
                try:
                    font, label, font_warnings = catalog.for_text(text, element)
                except MissingFontError:
                    raise
                page_warnings.extend(
                    f"Element {element.id}: {warning}"
                    for warning in font_warnings
                )

                original_size = float(getattr(element.font, "size", 11.0) or 11.0)
                if element.source == "ocr":
                    original_size = _clamp(original_size, 6.0, 72.0)
                color = _rgb_from_int(int(getattr(element.font, "color", 0) or 0))
                if element.source == "ocr":
                    # OCR has no reliable colour information.  Use black on
                    # light backgrounds and white on dark ones for contrast.
                    box = pymupdf.Rect(element.bbox)
                    fill = (
                        raster.sample_background(element.bbox)
                        if raster is not None
                        else (1.0, 1.0, 1.0)
                    )
                    color = (1.0, 1.0, 1.0) if _luminance(fill) < 0.45 else (0.0, 0.0, 0.0)

                align = _ALIGN_VALUES.get(element.alignment, 0)
                fit = _fit_text(
                    page=page,
                    rect=pymupdf.Rect(element.bbox),
                    text=text,
                    font=font,
                    settings=settings,
                    original_size=original_size,
                    align=align,
                    color=color,
                    element=element,
                    elements=layout_page.elements,
                    text_limits=text_limits,
                    horizontal_rules=horizontal_rules,
                    image_rects=image_rects,
                )
                fit_results.append((element.id, fit))
                if fit.expanded:
                    result.elements_expanded += 1
                if fit.font_reduced:
                    result.elements_font_reduced += 1
                if fit.spacing_adjusted:
                    result.elements_spacing_adjusted += 1
                if fit.shifted:
                    result.elements_shifted += 1
                if fit.truncated:
                    result.elements_truncated += 1
                if fit.status == "skipped":
                    result.elements_skipped += 1
                    continue

                result.elements_inserted += 1
                inserted_rects.append((element.id, fit.rect))

                page_box = pymupdf.Rect(page.mediabox)
                if (
                    fit.rect.y1 > float(page_box.y1) - 0.5
                    or fit.rect.x1 > float(page_box.x1) - 0.5
                    or fit.rect.x0 < float(page_box.x0) + 0.5
                    or fit.rect.y0 < float(page_box.y0) + 0.5
                ):
                    page_warnings.append(
                        f"Element {element.id}: [clipping] Adjusted text box "
                        f"{_bbox_str(fit.rect)} reaches the page edge and may be "
                        f"clipped. Original bbox "
                        f"{_bbox_str(pymupdf.Rect(element.bbox))}."
                    )
                if element.source != "ocr":
                    original_box = pymupdf.Rect(element.bbox)
                    for image_rect in image_rects:
                        before = _rect_intersection(original_box, image_rect)
                        after = _rect_intersection(fit.rect, image_rect)
                        if after > max(4.0, before + 2.0):
                            page_warnings.append(
                                f"Element {element.id}: [visual-overlap] Adjusted "
                                f"text box {_bbox_str(fit.rect)} now overlaps an "
                                "image/logo area more than the original text did; "
                                "check the preview."
                            )
                            break
                original_chars = len(_normalise_text(element.content or ""))
                if original_chars and len(text) > original_chars * 1.8:
                    page_warnings.append(
                        f"Element {element.id}: the translation is "
                        f"{len(text) / original_chars:.1f}x longer than the source "
                        "text; some layout adjustment was required."
                    )

            # --- 4. Detect overlaps with translated and unchanged text --------
            inserted_ids = {element_id for element_id, _ in inserted_rects}
            fit_by_id = {element_id: fit for element_id, fit in fit_results}
            overlap_map: dict[str, set[str]] = {}
            comparisons: list[
                tuple[str, pymupdf.Rect, str, pymupdf.Rect]
            ] = []
            for first_index in range(len(inserted_rects)):
                first_id, first_rect = inserted_rects[first_index]
                for second_index in range(first_index + 1, len(inserted_rects)):
                    second_id, second_rect = inserted_rects[second_index]
                    comparisons.append(
                        (first_id, first_rect, second_id, second_rect)
                    )
            for first_id, first_rect in inserted_rects:
                for other in layout_page.elements:
                    if other.id in inserted_ids or other.id in visual_ids:
                        continue
                    if not (other.content or "").strip():
                        continue
                    comparisons.append(
                        (
                            first_id,
                            first_rect,
                            other.id,
                            pymupdf.Rect(other.bbox),
                        )
                    )

            overlaps = 0
            for first_id, first_rect, second_id, second_rect in comparisons:
                area = _rect_intersection(first_rect, second_rect)
                if area <= 4.0:
                    continue
                smaller = min(
                    max(1.0, first_rect.width * first_rect.height),
                    max(1.0, second_rect.width * second_rect.height),
                )
                ratio = area / smaller
                if ratio < 0.05:
                    continue
                overlaps += 1
                overlap_map.setdefault(first_id, set()).add(second_id)
                if second_id in inserted_ids:
                    overlap_map.setdefault(second_id, set()).add(first_id)
                if overlaps <= 10:
                    fit = fit_by_id.get(first_id)
                    size_note = (
                        f" at {fit.font_size:.1f} pt" if fit is not None else ""
                    )
                    page_warnings.append(
                        f"Element {first_id}: [overlap] Translated text{size_note} "
                        f"box {_bbox_str(first_rect)} overlaps element {second_id} "
                        f"box {_bbox_str(second_rect)} by {area:.1f} pt² "
                        f"({ratio * 100:.1f}% of the smaller box); check the "
                        "preview for colliding text. Reason: the adjusted text "
                        "box is larger than the free space between neighbours. "
                        "Overlap status: detected."
                    )
            result.overlaps = overlaps
            if overlaps > 10:
                page_warnings.append(
                    f"[overlap] {overlaps - 10} additional text overlap(s) were "
                    "detected on this page."
                )

            # Attach the final overlap result to each fitting warning now that
            # all translated boxes are known.  This keeps the page, element,
            # font sizes, both bounding boxes, reason and overlap status in one
            # self-contained message for the UI and layout JSON.
            for element_id, fit in fit_results:
                if not fit.warnings:
                    continue
                others = sorted(overlap_map.get(element_id, ()))
                if others:
                    preview = ", ".join(others[:3])
                    suffix = (
                        f" and {len(others) - 3} more"
                        if len(others) > 3
                        else ""
                    )
                    status = f"detected with {preview}{suffix}"
                else:
                    status = "none detected"
                for warning in fit.warnings:
                    page_warnings.append(
                        f"Element {element_id}: {warning} "
                        f"Overlap status: {status}."
                    )

            if original_rotation:
                page.set_rotation(original_rotation)

            # --- 5. Verify page geometry and non-text visuals -----------------
            try:
                result.images_after = len(page.get_image_info())
                drawings_after = page.get_drawings()
                result.drawings_after = len(drawings_after)
                drawing_signatures_after = {
                    (
                        round(float(drawing["rect"].x0), 1),
                        round(float(drawing["rect"].y0), 1),
                        round(float(drawing["rect"].x1), 1),
                        round(float(drawing["rect"].y1), 1),
                    )
                    for drawing in drawings_after
                }
            except Exception:  # pragma: no cover - defensive
                drawing_signatures_after = set()
            if result.images_after < result.images_before:
                page_warnings.append(
                    f"{result.images_before - result.images_after} image(s) could "
                    "not be preserved on this page."
                )
            missing_drawings = len(
                drawing_signatures_before - drawing_signatures_after
            )
            if missing_drawings:
                page_warnings.append(
                    f"{missing_drawings} original vector drawing(s) could not be "
                    "located after reconstruction; check borders or table lines."
                )
            if result.drawings_after < result.drawings_before:
                page_warnings.append(
                    f"{result.drawings_before - result.drawings_after} vector "
                    "drawing(s) fewer than before reconstruction."
                )
            if page.rotation != original_rotation:
                page_warnings.append(
                    "The page rotation changed during reconstruction."
                )
            current_mediabox = pymupdf.Rect(page.mediabox)
            if (
                abs(current_mediabox.width - original_mediabox.width) > 0.1
                or abs(current_mediabox.height - original_mediabox.height) > 0.1
            ):
                page_warnings.append(
                    "The page dimensions changed during reconstruction."
                )

            page_results.append(result)
            if progress:
                progress(index + 1, document.page_count, "reconstructing")

        # Subset embedded fonts to keep the output small.  Failure is not fatal.
        try:
            document.subset_fonts(verbose=False)
        except Exception as exc:  # pragma: no cover - font specific
            document_warnings.append(
                f"Font subsetting was skipped ({exc}); the output PDF may be larger."
            )

        try:
            output = document.tobytes(garbage=3, deflate=True)
        except Exception as exc:
            raise ReconstructionError(
                f"The reconstructed PDF could not be serialized: {exc}"
            ) from exc

        if not output:
            raise ReconstructionError(
                "The reconstructed PDF is empty. The original file was not modified."
            )

        for page in page_results:
            page.warnings = [
                warning
                if warning.startswith("Page ")
                else f"Page {page.page_number}: {warning}"
                for warning in page.warnings
            ]
            document_warnings.extend(page.warnings)

        return ReconstructionResult(
            content=output,
            page_count=document.page_count,
            pages=page_results,
            warnings=document_warnings,
            elapsed_seconds=time.perf_counter() - started,
            output_size=len(output),
            metadata={
                "elements_translated": len(translated_elements),
                "elements_inserted": sum(
                    page.elements_inserted for page in page_results
                ),
                "elements_skipped": sum(
                    page.elements_skipped for page in page_results
                ),
                "elements_expanded": sum(
                    page.elements_expanded for page in page_results
                ),
                "elements_font_reduced": sum(
                    page.elements_font_reduced for page in page_results
                ),
                "elements_spacing_adjusted": sum(
                    page.elements_spacing_adjusted for page in page_results
                ),
                "elements_shifted": sum(
                    page.elements_shifted for page in page_results
                ),
                "elements_truncated": sum(
                    page.elements_truncated for page in page_results
                ),
                "overlaps": sum(page.overlaps for page in page_results),
                "images_before": sum(page.images_before for page in page_results),
                "images_after": sum(page.images_after for page in page_results),
                "drawings_before": sum(page.drawings_before for page in page_results),
                "drawings_after": sum(page.drawings_after for page in page_results),
            },
        )
    finally:
        document.close()


def reconstruct_pdf(
    pdf_content: bytes,
    layout: DocumentLayout,
    settings: Settings | None = None,
    progress=None,
) -> ReconstructionResult:
    """Alias kept for readability at call sites."""
    return reconstruct_document(pdf_content, layout, settings=settings, progress=progress)
