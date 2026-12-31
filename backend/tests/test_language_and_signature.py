"""Tests for conservative language classification and signature detection."""

from __future__ import annotations

from types import SimpleNamespace

import pymupdf

from app.services.language_service import classify_text, should_translate_nepali
from app.services.signature_service import detect_signature_regions


def test_common_nepali_sentence_is_classified_as_nepali():
    result = classify_text("नेपालको राजधानी काठमाडौं हो")
    assert result.language == "nepali"
    assert result.confidence >= 0.7
    assert should_translate_nepali("नेपालको राजधानी काठमाडौं हो", result.language)


def test_nepali_greeting_is_classified_as_nepali():
    result = classify_text("नमस्ते")
    assert result.language == "nepali"
    assert should_translate_nepali("नमस्ते", result.language)


def test_english_text_is_preserved():
    result = classify_text("Monthly financial report")
    assert result.language == "english"
    assert not should_translate_nepali("Monthly financial report", result.language)


def test_numbers_and_dates_are_protected():
    result = classify_text("२०८१/०५/१२, रु. १,२५,०००")
    assert result.language == "neutral"
    assert result.kind == "protected"
    assert not should_translate_nepali("१२,३४५.६७", result.language)


def test_short_devanagari_name_is_ambiguous_and_preserved():
    result = classify_text("राम")
    assert result.language == "ambiguous"
    assert not should_translate_nepali("राम", result.language)


def test_common_administrative_label_is_recognised_as_nepali():
    result = classify_text("पत्र संख्या: २०८१/०५/१२")
    assert result.language == "nepali"
    assert should_translate_nepali("पत्र संख्या: २०८१/०५/१२", result.language)


def test_hindi_quotation_is_not_auto_translated_as_nepali():
    result = classify_text("यह एक हिंदी वाक्य है")
    assert result.language == "ambiguous"
    assert not should_translate_nepali("यह एक हिंदी वाक्य है", result.language)


def test_empty_and_symbolic_content():
    assert classify_text("   ").kind == "empty"
    assert classify_text("@#$%").kind == "symbolic"


def _signature_page(draw_ink: bool) -> pymupdf.Document:
    document = pymupdf.open()
    page = document.new_page(width=400, height=300)
    page.insert_text((20, 50), "Signature:", fontsize=12)
    if draw_ink:
        for offset in (0, 4, 8):
            page.draw_line(
                (110, 45 + offset),
                (235, 38 + offset),
                color=(0, 0, 0),
                width=2.2,
            )
    return document


def test_signature_label_with_ink_is_detected():
    document = _signature_page(draw_ink=True)
    try:
        page = document[0]
        elements = [
            SimpleNamespace(content="Signature:", bbox=(20, 38, 90, 55))
        ]
        regions = detect_signature_regions(page, 1, elements)
    finally:
        document.close()

    assert len(regions) == 1
    region = regions[0]
    assert region.source == "label-and-ink"
    assert region.confidence >= 0.85
    assert region.replacement == "[signature]"
    assert region.bbox[2] > region.bbox[0]
    assert region.bbox[3] > region.bbox[1]


def test_signature_label_without_ink_is_not_detected():
    document = _signature_page(draw_ink=False)
    try:
        page = document[0]
        elements = [
            SimpleNamespace(content="Signature:", bbox=(20, 38, 90, 55))
        ]
        regions = detect_signature_regions(page, 1, elements)
    finally:
        document.close()

    assert regions == []


def test_page_without_signature_signals_has_no_regions():
    document = pymupdf.open()
    try:
        page = document.new_page(width=400, height=300)
        page.insert_text((20, 50), "Monthly report", fontsize=12)
        regions = detect_signature_regions(
            page,
            1,
            [SimpleNamespace(content="Monthly report", bbox=(20, 38, 140, 55))],
        )
    finally:
        document.close()

    assert regions == []
