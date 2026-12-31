"""Synthetic layout-regression cases for the existing PDF pipeline.

The fixture engine proves translation-to-layout wiring and Unicode insertion;
it does not measure NLLB translation quality.
"""

from __future__ import annotations

import io
from dataclasses import replace

import pymupdf
import pytest
from PIL import Image, ImageChops, ImageDraw, ImageFont

from app.config import get_settings
from app.services import ocr_service
from app.services.layout_service import analyze_pdf
from app.services.reconstruction_service import reconstruct_document
from app.services.translation_service import TranslationService


class FixtureTranslationEngine:
    provider_name = "fixture"
    model_id = "fixture-nepali-prefix"
    is_loaded = True

    def ensure_loaded(self) -> None:
        return None

    def count_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def translate(self, text: str, direction: str) -> str:
        assert direction == "en_to_ne"
        return f"नेपाली {text}"

    def status(self) -> dict:
        return {"provider": self.provider_name, "model": self.model_id}


def _settings():
    return replace(
        get_settings(),
        ocr_dpi=180,
        translation_batch_size=1,
        reconstruction_min_font_scale=0.55,
    )


def _run_pipeline(
    content: bytes,
    filename: str,
    *,
    enable_ocr: bool = True,
):
    settings = _settings()
    layout = analyze_pdf(
        content,
        filename,
        "en_to_ne",
        settings,
        enable_ocr=enable_ocr,
    )
    translation = TranslationService(
        engine=FixtureTranslationEngine(),
        settings=settings,
    ).translate_layout(layout, "en_to_ne")
    reconstruction = reconstruct_document(content, layout, settings=settings)
    return layout, translation, reconstruction


def _make_simple_text_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((50, 55), "COMMUNITY SERVICES REPORT", fontname="hebo", fontsize=24)
    page.insert_textbox(
        pymupdf.Rect(50, 70, 562, 105),
        "Annual implementation overview",
        fontname="heit",
        fontsize=14,
        align=1,
    )
    page.insert_textbox(
        pymupdf.Rect(50, 125, 562, 220),
        "The community project improves access to public services and supports "
        "local training across several districts.",
        fontname="helv",
        fontsize=11,
    )
    page.insert_textbox(
        pymupdf.Rect(60, 235, 550, 310),
        "• Improve public information access\n"
        "• Repair shared facilities\n"
        "1. Train local volunteers\n"
        "2. Publish quarterly reports",
        fontname="hebo",
        fontsize=11,
    )
    page.insert_textbox(
        pymupdf.Rect(350, 330, 562, 355),
        "Approved 3 December 2026",
        fontsize=10,
        align=2,
    )
    content = document.tobytes()
    document.close()
    return content


def _make_complex_table_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=600, height=500)
    table = pymupdf.Rect(40, 90, 560, 310)
    page.draw_rect(table, color=(0.2, 0.35, 0.5), fill=(0.94, 0.96, 0.98))
    page.draw_rect(
        pymupdf.Rect(40, 90, 560, 130),
        color=(0.15, 0.3, 0.45),
        fill=(0.15, 0.3, 0.45),
    )
    for y in (90, 130, 170, 215, 270, 310):
        page.draw_line((40, y), (560, y), color=(0.3, 0.4, 0.5), width=0.8)
    for x in (40, 210, 390, 560):
        page.draw_line((x, 130), (x, 310), color=(0.3, 0.4, 0.5), width=0.8)

    page.insert_text((52, 116), "Indicative budget summary", fontsize=14, color=(1, 1, 1))
    page.insert_text((52, 155), "Budget item", fontsize=10, fontname="hebo")
    page.insert_text((225, 155), "Estimated cost (NPR)", fontsize=10, fontname="hebo")
    page.insert_text((405, 155), "Share", fontsize=10, fontname="hebo")
    page.insert_textbox(
        pymupdf.Rect(50, 177, 200, 210),
        "Materials and repairs",
        fontsize=9,
    )
    page.insert_text((225, 195), "450,000", fontsize=10)
    page.insert_text((405, 195), "45%", fontsize=10)
    page.insert_textbox(
        pymupdf.Rect(50, 220, 200, 260),
        "Training workshops and field support",
        fontsize=9,
    )
    page.insert_text((225, 245), "250,000", fontsize=10)
    page.insert_text((405, 245), "25%", fontsize=10)
    page.insert_text((52, 294), "Total", fontsize=10, fontname="hebo")
    page.insert_text((225, 294), "700,000", fontsize=10, fontname="hebo")
    page.insert_text((405, 294), "70%", fontsize=10, fontname="hebo")

    # A small inset grid represents a nested table drawn with vector rules.
    page.draw_rect(pymupdf.Rect(400, 350, 560, 420), color=(0.3, 0.4, 0.5))
    page.draw_line((480, 350), (480, 420), color=(0.3, 0.4, 0.5))
    page.draw_line((400, 385), (560, 385), color=(0.3, 0.4, 0.5))
    page.insert_text((408, 374), "Rate", fontsize=9)
    page.insert_text((490, 374), "10%", fontsize=9)
    page.insert_text((408, 408), "Tax", fontsize=9)
    page.insert_text((490, 408), "70,000", fontsize=9)
    content = document.tobytes()
    document.close()
    return content


def _make_multipage_pdf() -> bytes:
    dimensions = [(595, 842), (842, 595), (612, 792), (540, 720)]
    document = pymupdf.open()
    for index, (width, height) in enumerate(dimensions):
        page = document.new_page(width=width, height=height)
        if index == 1:
            page.set_rotation(90)
        page.insert_text((36, 34), "COMMUNITY PROJECT | Annual report", fontsize=9)
        page.insert_text((42, 100), f"Section {index + 1}: implementation update", fontsize=18)
        page.insert_textbox(
            pymupdf.Rect(42, 125, width - 42, min(height - 80, 260)),
            "The field team completed the scheduled work and documented the "
            "results for the next reporting period.",
            fontsize=11,
        )
        page.insert_text((36, height - 35), f"Confidential report | Page {index + 1}", fontsize=8)
    content = document.tobytes()
    document.close()
    return content


def _make_image(content: str = "MIXED CONTENT CHART") -> bytes:
    image = Image.new("RGB", (480, 300), (248, 249, 252))
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 30, 450, 270), outline=(50, 80, 130), width=3)
    draw.rectangle((90, 130, 150, 240), fill=(70, 120, 200))
    draw.rectangle((210, 90, 270, 240), fill=(80, 170, 120))
    draw.text((40, 45), content, fill=(20, 30, 45))
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def _make_mixed_content_pdf(font_path: str) -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_font(fontname="Deva", fontfile=font_path)
    page.insert_text((44, 60), "Project contact and finance record", fontsize=18)
    page.insert_textbox(
        pymupdf.Rect(44, 85, 560, 145),
        "मिति 3 December 2026 | Project ID CDP-2026-014 | "
        "Email project.office@example.org | Telephone +977-01-5550123",
        fontname="Deva",
        fontsize=11,
    )
    page.insert_text((44, 180), "Total cost 1,000,000 NPR; approved share 45%.", fontsize=11)
    page.draw_rect(pymupdf.Rect(44, 210, 310, 340), color=(0.2, 0.3, 0.5))
    page.draw_line((44, 275), (310, 275), color=(0.2, 0.3, 0.5))
    page.insert_image(pymupdf.Rect(350, 210, 550, 340), stream=_make_image())
    page.insert_text((350, 355), "Figure 1: Work plan", fontsize=9)
    content = document.tobytes()
    document.close()
    return content


def _make_complex_formatting_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.draw_rect(pymupdf.Rect(24, 24, 588, 768), color=(0.1, 0.2, 0.4), width=2)
    page.draw_rect(
        pymupdf.Rect(42, 90, 570, 145),
        color=(0.2, 0.3, 0.5),
        fill=(0.9, 0.94, 0.98),
    )
    page.insert_text((50, 62), "TWO-COLUMN FIELD REPORT", fontname="hebo", fontsize=19)
    page.insert_textbox(
        pymupdf.Rect(48, 105, 300, 240),
        "Left column\n\nCommunity consultation\nLocal services improved",
        fontsize=11,
    )
    page.insert_textbox(
        pymupdf.Rect(320, 105, 564, 240),
        "Right column\n\nTraining completed\nFollow-up planned",
        fontname="tiro",
        fontsize=11,
    )
    page.insert_textbox(
        pymupdf.Rect(48, 700, 564, 738),
        "Footnote 1: Verify figures before publication.",
        fontsize=8,
        color=(0.25, 0.25, 0.25),
    )
    page.insert_text(
        (205, 390),
        "CONFIDENTIAL",
        fontsize=22,
        color=(0.75, 0.75, 0.75),
        morph=(pymupdf.Point(205, 390), pymupdf.Matrix(45)),
    )
    content = document.tobytes()
    document.close()
    return content


def _pdf_metrics(content: bytes) -> list[dict]:
    document = pymupdf.open(stream=content, filetype="pdf")
    try:
        return [
            {
                "size": (round(page.mediabox.width, 2), round(page.mediabox.height, 2)),
                "rotation": page.rotation,
                "images": len(page.get_image_info()),
                "drawings": len(page.get_drawings()),
                "text": page.get_text("text"),
            }
            for page in document
        ]
    finally:
        document.close()


def _text_spans(content: bytes) -> list[dict]:
    document = pymupdf.open(stream=content, filetype="pdf")
    try:
        return [
            span
            for block in document[0].get_text("dict")["blocks"]
            if block.get("type") == 0
            for line in block.get("lines", [])
            for span in line.get("spans", [])
            if span.get("text", "").strip()
        ]
    finally:
        document.close()


def _canonical_text(text: str) -> str:
    return text.translate(str.maketrans({chr(code): "-" for code in range(0x2010, 0x2016)}))


def test_category_a_simple_text_preserves_hierarchy_and_alignment():
    original = _make_simple_text_pdf()
    layout, summary, result = _run_pipeline(original, "simple.pdf", enable_ocr=False)
    metrics = _pdf_metrics(result.content)
    original_metrics = _pdf_metrics(original)

    assert summary["translated"] >= 5
    assert len(layout.pages[0].elements) >= 5
    assert any(element.font.bold for element in layout.pages[0].elements)
    assert any(element.font.italic for element in layout.pages[0].elements)
    assert any(element.alignment in {"center", "right"} for element in layout.pages[0].elements)
    assert "नेपाली" in metrics[0]["text"]
    assert len(metrics) == len(original_metrics) == 1
    assert metrics[0]["size"] == original_metrics[0]["size"]
    sizes = [span["size"] for span in _text_spans(result.content)]
    assert max(sizes) >= 18
    assert min(sizes) < max(sizes)


def test_category_b_complex_table_preserves_rules_rows_and_numbers():
    original = _make_complex_table_pdf()
    original_metrics = _pdf_metrics(original)
    layout, summary, result = _run_pipeline(original, "table.pdf", enable_ocr=False)
    output_metrics = _pdf_metrics(result.content)

    assert summary["translated"] > 5
    assert any(
        "table-like" in note.casefold()
        for element in layout.pages[0].elements
        for note in element.notes
    )
    assert output_metrics[0]["drawings"] == original_metrics[0]["drawings"]
    assert all(value in output_metrics[0]["text"] for value in ("450,000", "250,000", "700,000", "10%", "70,000"))
    assert "नेपाली" in output_metrics[0]["text"]
    output_spans = _text_spans(result.content)
    first_item = next(
        span for span in output_spans if "Materials" in span.get("text", "")
    )
    first_cost = next(
        span for span in output_spans if "450,000" in span.get("text", "")
    )
    first_share = next(
        span for span in output_spans if "45%" in span.get("text", "")
    )
    # A first-column translation must not inherit the whole row/cost/share
    # region when its visible span is measured after insertion.
    assert first_item["bbox"][2] < first_cost["bbox"][0]
    assert first_cost["bbox"][2] < first_share["bbox"][0]


def test_category_c_four_pages_preserve_individual_geometry_and_repeated_matter():
    original = _make_multipage_pdf()
    original_metrics = _pdf_metrics(original)
    layout, summary, result = _run_pipeline(original, "multipage.pdf", enable_ocr=False)
    output_metrics = _pdf_metrics(result.content)

    assert summary["translated"] > 0
    assert len(layout.pages) == len(original_metrics) == len(output_metrics) == 4
    for before, after in zip(original_metrics, output_metrics):
        assert after["size"] == before["size"]
        assert after["rotation"] == before["rotation"]
        assert "नेपाली" in after["text"]
        assert "Page" in after["text"]


def test_category_d_scanned_pdf_mocked_ocr_preserves_image_and_reports_confidence(monkeypatch):
    image = _make_image("SCANNED ENGLISH REPORT")
    document = pymupdf.open()
    page = document.new_page(width=400, height=280)
    page.insert_image(page.rect, stream=image)
    original = document.tobytes()
    document.close()

    words = [
        ocr_service.OCRWord("SCANNED", (45, 50, 105, 68), 32.0),
        ocr_service.OCRWord("REPORT", (112, 50, 165, 68), 32.0),
    ]
    line = ocr_service.OCRLine(
        text="SCANNED REPORT",
        bbox=(45, 50, 165, 68),
        confidence=0.32,
        block_num=1,
        par_num=1,
        line_num=1,
        words=words,
    )
    monkeypatch.setattr(
        ocr_service,
        "ocr_page",
        lambda *_args, **_kwargs: ocr_service.OCRPageResult(
            lines=[line],
            dpi=180,
            languages="eng",
            mean_confidence=0.32,
            low_confidence_words=2,
            warnings=["Low-confidence synthetic scan fixture."],
        ),
    )

    layout, summary, result = _run_pipeline(original, "scan.pdf")
    before = _pdf_metrics(original)[0]
    after = _pdf_metrics(result.content)[0]
    assert summary["translated"] == 1
    assert layout.pages[0].source == "ocr"
    assert layout.pages[0].ocr_used is True
    assert layout.pages[0].ocr_confidence == pytest.approx(0.32)
    assert before["images"] == after["images"] == 1
    assert "नेपाली" in after["text"]

    original_doc = pymupdf.open(stream=original, filetype="pdf")
    translated_doc = pymupdf.open(stream=result.content, filetype="pdf")
    try:
        before_pix = Image.open(io.BytesIO(original_doc[0].get_pixmap().tobytes("png"))).convert("RGB")
        after_pix = Image.open(io.BytesIO(translated_doc[0].get_pixmap().tobytes("png"))).convert("RGB")
        assert ImageChops.difference(before_pix.crop((300, 200, 390, 270)), after_pix.crop((300, 200, 390, 270))).getbbox() is None
    finally:
        original_doc.close()
        translated_doc.close()


def test_category_e_mixed_content_keeps_contacts_numeric_values_and_visuals(
    devanagari_font,
):
    if not devanagari_font:
        pytest.skip("No Devanagari font is installed for the mixed-script fixture.")
    original = _make_mixed_content_pdf(devanagari_font)
    before = _pdf_metrics(original)[0]
    layout, summary, result = _run_pipeline(original, "mixed.pdf", enable_ocr=False)
    after = _pdf_metrics(result.content)[0]

    assert summary["translated"] >= 3
    assert before["images"] == after["images"] == 1
    assert before["drawings"] == after["drawings"]
    canonical = _canonical_text(after["text"])
    assert all(
        value in canonical
        for value in (
            "CDP-2026-014",
            "project.office@example.org",
            "+977-01-5550123",
            "1,000,000",
            "45%",
        )
    )
    assert any("\u0900" <= char <= "\u097f" for char in after["text"])
    assert layout.pages[0].text_element_count >= 3


def test_category_f_complex_formatting_retains_rotated_watermark_unchanged():
    original = _make_complex_formatting_pdf()
    layout, summary, result = _run_pipeline(original, "complex.pdf", enable_ocr=False)
    after = _pdf_metrics(result.content)[0]
    watermark = next(
        element for element in layout.pages[0].elements if "CONFIDENTIAL" in element.content
    )

    assert summary["skipped"] >= 1
    assert watermark.translation_status == "skipped"
    assert watermark.translated_text == watermark.content
    assert "CONFIDENTIAL" in after["text"]
    assert "नेपाली" in after["text"]
    assert any("unsupported-orientation" in warning for warning in summary["warnings"])
    assert _pdf_metrics(original)[0]["drawings"] == after["drawings"]
