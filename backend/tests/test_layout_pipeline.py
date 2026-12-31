"""Layout analysis and reconstruction tests for mixed/rotated/table cases."""

from __future__ import annotations

import io
from dataclasses import replace

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.config import get_settings
from app.services import ocr_service
from app.services.layout_service import (
    DocumentLayout,
    FontInfo,
    LayoutElement,
    LayoutPage,
    analyze_pdf,
)
from app.services.reconstruction_service import (
    _truncate_to_fit,
    reconstruct_document,
)
from app.services.ocr_service import _pixel_rect_to_pdf
from app.services.pdf_encoding import DecodeStats, PageTextDecoder
from app.services.translation_service import TranslationService

from .test_translation_unit import FakeEngine


def _settings(**overrides):
    return replace(get_settings(), **overrides)


def _image_page_pdf(text: str = "SCANNED REPORT") -> bytes:
    image = Image.new("RGB", (1000, 700), (250, 248, 240))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 48)
    except OSError:  # pragma: no cover - non-Windows fallback
        font = ImageFont.load_default()
    draw.text((80, 80), text, fill=(20, 20, 20), font=font)
    draw.text((80, 170), "This is image-only OCR content.", fill=(20, 20, 20), font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    document = pymupdf.open()
    page = document.new_page(width=400, height=280)
    page.insert_image(page.rect, stream=buffer.getvalue())
    data = document.tobytes()
    document.close()
    return data


def _image_bytes(color=(80, 100, 220)) -> bytes:
    image = Image.new("RGB", (80, 80), (220, 230, 250))
    draw = ImageDraw.Draw(image)
    draw.ellipse((8, 8, 72, 72), fill=color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_digital_table_cells_are_split_into_separate_elements():
    document = pymupdf.open()
    page = document.new_page(width=400, height=300)
    page.insert_text((40, 50), "Monthly expenses", fontsize=14)
    page.insert_text((40, 110), "Rent", fontsize=12)
    page.insert_text((250, 110), "25,000", fontsize=12)
    page.insert_text((40, 160), "Food", fontsize=12)
    page.insert_text((250, 160), "12,000", fontsize=12)
    page.draw_line((40, 125), (360, 125), width=1)
    data = document.tobytes()
    document.close()

    layout = analyze_pdf(data, "table.pdf", "en_to_ne", _settings())

    contents = [element.content for element in layout.pages[0].elements]
    assert "Rent" in contents
    assert "25,000" in contents
    assert "Food" in contents
    assert "12,000" in contents
    assert "Rent 25,000" not in contents
    assert any("table-like" in note for element in layout.pages[0].elements for note in element.notes)


def test_mixed_page_uses_digital_text_without_duplicate_ocr():
    document = pymupdf.open()
    page = document.new_page(width=400, height=500)
    page.insert_text((40, 60), "Monthly financial report", fontsize=16)
    page.insert_text((40, 100), "Revenue was 1,250,000 NPR.", fontsize=12)
    # Cover >15% of the page so the page is classified as mixed (text + image).
    page.insert_image(pymupdf.Rect(200, 250, 390, 490), stream=_image_bytes())
    data = document.tobytes()
    document.close()

    layout = analyze_pdf(data, "mixed.pdf", settings=_settings())

    page_layout = layout.pages[0]
    assert page_layout.page_type == "mixed"
    assert page_layout.source == "digital"
    assert page_layout.ocr_used is False
    assert page_layout.elements
    assert all(element.source == "digital" for element in page_layout.elements)


def test_mixed_pdf_classifies_digital_and_scanned_pages_independently(monkeypatch):
    try:
        languages = ocr_service.available_languages()
    except ocr_service.OCRError as exc:
        pytest.skip(f"Tesseract OCR unavailable: {exc}")
    if "eng" not in languages:  # pragma: no cover - environment specific
        pytest.skip("Tesseract English language data is unavailable.")

    digital = pymupdf.open()
    first = digital.new_page(width=400, height=300)
    first.insert_text((40, 60), "Digital page with selectable text.", fontsize=12)
    scanned_stream = _image_page_pdf()
    scanned = pymupdf.open(stream=scanned_stream, filetype="pdf")
    digital.insert_pdf(scanned)
    data = digital.tobytes()
    digital.close()
    scanned.close()

    layout = analyze_pdf(
        data, "mixed-two-pages.pdf", settings=_settings(ocr_dpi=200)
    )

    assert layout.total_pages == 2
    assert layout.pages[0].page_type == "digital"
    assert layout.pages[0].source == "digital"
    assert layout.pages[0].ocr_used is False
    assert layout.pages[1].page_type == "scanned"
    assert layout.pages[1].source == "ocr"
    assert layout.pages[1].ocr_used is True
    assert layout.pages[1].elements
    assert layout.pages[1].ocr_confidence is not None


def test_ocr_failure_is_reported_per_page(monkeypatch):
    def fail_ocr(*args, **kwargs):
        raise ocr_service.OCRError("simulated Tesseract failure")

    monkeypatch.setattr(ocr_service, "ocr_page", fail_ocr)
    layout = analyze_pdf(_image_page_pdf(), "scan.pdf", settings=_settings())

    page = layout.pages[0]
    assert page.page_type == "scanned"
    assert page.ocr_used is False
    assert not page.elements
    assert any("OCR failed" in warning for warning in page.warnings)
    assert layout.warnings and "requires OCR" in layout.warnings[0]


def test_rotated_page_keeps_rotation_and_dimensions_after_reconstruction():
    document = pymupdf.open()
    page = document.new_page(width=400, height=600)
    page.set_rotation(90)
    page.insert_text((50, 80), "Rotated report heading", fontsize=14)
    page.insert_text((50, 120), "This text is on a rotated page.", fontsize=12)
    data = document.tobytes()
    document.close()

    settings = _settings()
    layout = analyze_pdf(data, "rotated.pdf", "en_to_ne", settings)
    assert layout.pages[0].rotation == 90
    assert layout.pages[0].elements

    service = TranslationService(engine=FakeEngine(), settings=settings)
    summary = service.translate_layout(layout, "en_to_ne")
    assert summary["translated"] >= 1

    result = reconstruct_document(data, layout, settings=settings)
    output = pymupdf.open(stream=result.content, filetype="pdf")
    try:
        assert output.page_count == 1
        assert output[0].rotation == 90
        assert abs(output[0].mediabox.width - 400) < 0.1
        assert abs(output[0].mediabox.height - 600) < 0.1
    finally:
        output.close()


def test_overflow_is_warned_and_never_silently_dropped():
    document = pymupdf.open()
    page = document.new_page(width=200, height=100)
    page.insert_text((20, 40), "Short", fontsize=12)
    data = document.tobytes()
    document.close()

    element = LayoutElement(
        id="p1-e1",
        page_number=1,
        type="text",
        content="Short",
        bbox=(18.0, 28.0, 62.0, 44.0),
        source="digital",
        font=FontInfo(name="helv", size=12.0, color=0, flags=0),
        confidence=1.0,
        translated_text=(
            "This translation is deliberately much longer than the original "
            "box can hold, so the reconstruction must shrink, expand or "
            "truncate it and report exactly what happened."
        ),
        translation_status="success",
    )
    layout = DocumentLayout(
        document_id="overflow",
        filename="overflow.pdf",
        total_pages=1,
        pages=[
            LayoutPage(
                page_number=1,
                width=200,
                height=100,
                rotation=0,
                page_type="digital",
                source="digital",
                elements=[element],
            )
        ],
        direction="en_to_ne",
    )

    result = reconstruct_document(data, layout, settings=_settings())
    combined = "\n".join(result.warnings).lower()
    assert result.elements_inserted + result.elements_skipped == 1
    assert (
        "shrunk" in combined
        or "truncated" in combined
        or "could not be placed" in combined
    )
    detailed = [
        warning
        for warning in result.warnings
        if "Page 1" in warning and "Element p1-e1" in warning
    ]
    assert detailed
    assert any(
        "pt" in warning
        and "bbox" in warning
        and "Reason:" in warning
        and "Overlap status:" in warning
        for warning in detailed
    )
    assert any(
        "minor-shrink" in warning or "significant-shrink" in warning
        for warning in detailed
    )


def test_truncation_does_not_insert_ellipsis_when_no_word_fits():
    document = pymupdf.open()
    page = document.new_page(width=100, height=100)
    result = _truncate_to_fit(
        page,
        pymupdf.Rect(10, 10, 10.1, 10.2),
        "unplaceable",
        pymupdf.Font("helv"),
        6.0,
        0,
        (0.0, 0.0, 0.0),
    )
    document.close()

    assert result is None


def test_ocr_bbox_maps_pixels_to_unrotated_crop_coordinates():
    document = pymupdf.open()
    page = document.new_page(width=400, height=600)
    page.set_cropbox(pymupdf.Rect(50, 100, 350, 500))
    page.set_rotation(90)

    rect, pixel_bbox, clipped = _pixel_rect_to_pdf(
        page,
        40,
        60,
        80,
        40,
        2.0,
        image_size=(800, 600),
    )
    document.close()

    assert tuple(rect) == pytest.approx((30.0, 340.0, 50.0, 380.0))
    assert pixel_bbox == (40.0, 60.0, 120.0, 100.0)
    assert not clipped


def test_ocr_bbox_reports_partial_crop_clipping():
    document = pymupdf.open()
    page = document.new_page(width=100, height=100)

    rect, pixel_bbox, clipped = _pixel_rect_to_pdf(
        page,
        -4,
        10,
        12,
        8,
        1.0,
        image_size=(100, 100),
    )
    document.close()

    assert tuple(rect) == pytest.approx((0.0, 10.0, 8.0, 18.0))
    assert pixel_bbox == (-4.0, 10.0, 8.0, 18.0)
    assert clipped


def _blank_pdf(width: float = 400, height: float = 300) -> bytes:
    document = pymupdf.open()
    document.new_page(width=width, height=height)
    data = document.tobytes()
    document.close()
    return data


def _element(
    element_id: str,
    bbox: tuple[float, float, float, float],
    content: str,
    translated: str,
    size: float = 12.0,
    alignment: str = "left",
    status: str = "success",
) -> LayoutElement:
    return LayoutElement(
        id=element_id,
        page_number=1,
        type="text",
        content=content,
        bbox=bbox,
        source="digital",
        font=FontInfo(name="helv", size=size, color=0, flags=0),
        confidence=1.0,
        alignment=alignment,
        translated_text=translated,
        translation_status=status,
    )


def _layout(
    elements: list[LayoutElement], width: float = 400, height: float = 300
) -> DocumentLayout:
    return DocumentLayout(
        document_id="fit-test",
        filename="fit-test.pdf",
        total_pages=1,
        pages=[
            LayoutPage(
                page_number=1,
                width=width,
                height=height,
                rotation=0,
                page_type="digital",
                source="digital",
                elements=elements,
            )
        ],
        direction="en_to_ne",
    )


def _spans(content: bytes) -> list[dict]:
    document = pymupdf.open(stream=content, filetype="pdf")
    try:
        spans: list[dict] = []
        for block in document[0].get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if (span.get("text") or "").strip():
                        spans.append(span)
        return spans
    finally:
        document.close()


def test_short_translation_keeps_original_font_size():
    element = _element(
        "p1-e1", (40.0, 50.0, 180.0, 68.0), "Greeting", "Hello there"
    )
    result = reconstruct_document(
        _blank_pdf(), _layout([element]), settings=_settings()
    )

    assert result.elements_inserted == 1
    assert result.metadata["elements_font_reduced"] == 0
    assert not any(
        "minor-shrink" in warning or "significant-shrink" in warning
        for warning in result.warnings
    )
    spans = _spans(result.content)
    assert any("Hello there" in span["text"] for span in spans)
    fitted = next(span for span in spans if "Hello there" in span["text"])
    assert abs(float(fitted["size"]) - 12.0) < 0.2


def test_long_translation_expands_widely_at_original_size():
    element = _element(
        "p1-e1",
        (40.0, 50.0, 100.0, 68.0),
        "Short",
        "Longer translation still fits nicely",
    )
    footer = _element(
        "p1-e2",
        (300.0, 150.0, 360.0, 168.0),
        "Footer",
        "Footer",
        status="skipped",
    )
    result = reconstruct_document(
        _blank_pdf(), _layout([element, footer]), settings=_settings()
    )

    assert result.elements_inserted == 1
    assert result.metadata["elements_expanded"] == 1
    assert result.metadata["elements_font_reduced"] == 0
    expanded_warning = next(
        warning
        for warning in result.warnings
        if "[layout-expanded]" in warning
    )
    assert "widened by" in expanded_warning
    assert "12.0 pt (original 12.0 pt)" in expanded_warning
    assert "Reason:" in expanded_warning
    assert "Overlap status: none detected" in expanded_warning

    fitted = next(
        span for span in _spans(result.content) if "Longer" in span["text"]
    )
    assert abs(float(fitted["size"]) - 12.0) < 0.2
    assert fitted["bbox"][2] - fitted["bbox"][0] > 150.0


def test_table_cell_text_stays_inside_rules_and_wraps():
    document = pymupdf.open()
    page = document.new_page(width=400, height=300)
    for y in (100, 140, 180):
        page.draw_line((40, y), (360, y), width=1)
    for x in (40, 200, 360):
        page.draw_line((x, 100), (x, 180), width=1)
    data = document.tobytes()
    document.close()

    element = _element(
        "p1-e1",
        (50.0, 110.0, 190.0, 124.0),
        "Item",
        "A much longer item description that wraps",
        size=10.0,
    )
    third_column = _element(
        "p1-e2",
        (300.0, 110.0, 350.0, 124.0),
        "Total",
        "Total",
        size=10.0,
        status="skipped",
    )
    result = reconstruct_document(
        data, _layout([element, third_column]), settings=_settings()
    )

    assert result.elements_inserted == 1
    for span in _spans(result.content):
        if "much" not in span["text"] and "longer" not in span["text"]:
            continue
        bbox = span["bbox"]
        assert bbox[0] >= 49.0
        assert bbox[2] <= 200.5
        assert bbox[1] >= 99.5
        assert bbox[3] <= 140.5


def test_translation_expands_away_from_images():
    document = pymupdf.open()
    page = document.new_page(width=400, height=300)
    page.insert_image(
        pymupdf.Rect(40, 80, 200, 200), stream=_image_bytes()
    )
    data = document.tobytes()
    document.close()

    element = _element(
        "p1-e1",
        (40.0, 40.0, 200.0, 60.0),
        "Note",
        "This note wraps before the image below it",
    )
    result = reconstruct_document(data, _layout([element]), settings=_settings())

    assert result.elements_inserted == 1
    assert not any("[visual-overlap]" in warning for warning in result.warnings)
    for span in _spans(result.content):
        if "note" not in span["text"] and "wraps" not in span["text"]:
            continue
        assert span["bbox"][3] <= 80.5


def test_translation_does_not_expand_sideways_into_an_image():
    document = pymupdf.open()
    page = document.new_page(width=400, height=300)
    page.insert_image(
        pymupdf.Rect(250, 40, 380, 120), stream=_image_bytes()
    )
    data = document.tobytes()
    document.close()

    element = _element(
        "p1-e1",
        (40.0, 50.0, 100.0, 68.0),
        "Note",
        "A sideways translation that would otherwise run into the image",
    )
    result = reconstruct_document(data, _layout([element]), settings=_settings())

    assert result.elements_inserted == 1
    assert not any("[visual-overlap]" in warning for warning in result.warnings)
    for span in _spans(result.content):
        if not span["text"].strip():
            continue
        assert span["bbox"][2] <= 249.5


def test_upward_shift_is_capped_to_preserve_position():
    element = _element(
        "p1-e1",
        (40.0, 20.0, 140.0, 38.0),
        "Note",
        "A note that needs two lines to fit here",
    )
    neighbour = _element(
        "p1-e2",
        (40.0, 45.0, 140.0, 63.0),
        "Next",
        "Next",
        status="skipped",
    )
    result = reconstruct_document(
        _blank_pdf(), _layout([element, neighbour]), settings=_settings()
    )

    assert result.elements_inserted == 1
    shift_warning = next(
        warning
        for warning in result.warnings
        if "[layout-expanded]" in warning and "shifted up by" in warning
    )
    shift_value = float(
        shift_warning.split("shifted up by", 1)[1].split("pt", 1)[0].strip()
    )
    assert 0.0 < shift_value <= 12.1
    fitted = next(
        span for span in _spans(result.content) if "note" in span["text"]
    )
    assert fitted["bbox"][1] >= 7.9



def _legacy_decoder(codes, family, name='Gen_Preeti'):
    decoder = object.__new__(PageTextDecoder)
    decoder._fonts = {name: (codes, family, name)}
    decoder.legacy_fonts = {name} if family else set()
    decoder.stats = DecodeStats()
    return decoder


def test_legacy_decoder_treats_code_32_as_a_letter_not_a_space():
    # Gen_Preeti: code 9 -> MT32 (real space), code 32 -> MT110 (letter ?).
    decoder = _legacy_decoder({9: 'MT32', 32: 'MT110'}, 'preeti')

    # U+0020 must go through the map (MT110 -> n -> ?).  It is not a space.
    assert decoder.decode(' ', 'Gen_Preeti') == '\u0932'
    # A genuine space and a real letter around it survive.
    assert decoder.decode(' \t ', 'Gen_Preeti') == '\u0932 \u0932'


def test_legacy_decoder_marks_unreadable_legacy_text():
    decoder = _legacy_decoder({}, 'preeti')
    decoded = decoder.decode('\x01' * 12, 'Gen_Preeti')

    assert decoded == ''
    assert decoder.stats.legacy_without_devanagari is True
    assert decoder.stats.bad_ratio == 1.0

    decoder.stats.observe('\u0915\u093e\u0920\u092e\u093e\u0921\u094c\u0902')
    assert decoder.stats.legacy_without_devanagari is False


def test_ascii_mt_fonts_decode_without_devanagari_conversion():
    decoder = _legacy_decoder({13: 'MT32', 65: 'MT65'}, None, name='Gen_Times')

    assert decoder.decode('A\rB', 'Gen_Times') == 'A B'

