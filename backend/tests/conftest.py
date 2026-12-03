"""Shared pytest fixtures.

PDF fixtures are generated at test time with PyMuPDF.  A Devanagari-capable
font is required for Nepali tests; on this Windows machine Nirmala UI is
available.  The tests skip the Nepali PDF case on systems without such a font
instead of silently asserting on garbled text.
"""

from __future__ import annotations

import os
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings

DEVANAGARI_SAMPLE = (
    "नमस्ते संसार। यो एक परीक्षण हो।\n"
    "काठमाडौं नेपालको राजधानी हो। मिति १२ जुन २०२४।"
)
ENGLISH_SAMPLE = (
    "Hello world. This is a test.\n"
    "Kathmandu is the capital of Nepal. The date is 12 June 2024."
)
MIXED_SAMPLE = "नमस्ते Hello world. यो mixed text हो। 2024"


def _devanagari_font() -> str | None:
    candidates = [
        r"C:\Windows\Fonts\Nirmala.ttf",
        r"C:\Windows\Fonts\NirmalaB.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf",
        "/System/Library/Fonts/Devanagari Sangam MN.ttc",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate
    return None


@pytest.fixture(scope="session")
def devanagari_font() -> str | None:
    return _devanagari_font()


def make_pdf(pages: list[str], font_path: str | None = None) -> bytes:
    """Build a small selectable-text PDF entirely in memory."""
    document = pymupdf.open()
    try:
        for index, text in enumerate(pages):
            page = document.new_page()
            if not text:
                continue
            needs_devanagari = any("\u0900" <= char <= "\u097F" for char in text)
            if needs_devanagari and font_path:
                page.insert_font(fontname="Deva", fontfile=font_path)
                page.insert_textbox(
                    pymupdf.Rect(50, 50, 550, 750),
                    text,
                    fontname="Deva",
                    fontsize=12,
                )
            else:
                page.insert_textbox(
                    pymupdf.Rect(50, 50, 550, 750),
                    text,
                    fontname="helv",
                    fontsize=12,
                )
        return document.tobytes()
    finally:
        document.close()


@pytest.fixture
def multipage_pdf_bytes() -> bytes:
    return make_pdf(
        [
            "Page one contains selectable English text.",
            "Page two continues the document with more text.",
            "Page three is the final page.",
        ]
    )


@pytest.fixture
def mixed_pdf_bytes(devanagari_font) -> bytes:
    if not devanagari_font:
        pytest.skip("No Devanagari font available for the mixed-script PDF test.")
    return make_pdf(["नमस्ते Hello world. यो mixed text हो। 2024"], devanagari_font)


@pytest.fixture
def nepali_pdf_bytes(devanagari_font) -> bytes:
    if not devanagari_font:
        pytest.skip("No Devanagari font available for the Nepali PDF test.")
    return make_pdf([DEVANAGARI_SAMPLE], devanagari_font)


@pytest.fixture
def blank_pdf_bytes() -> bytes:
    return make_pdf([""])


@pytest.fixture
def encrypted_pdf_bytes() -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((50, 50), "Protected document")
    data = document.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-password",
        user_pw="user-password",
    )
    document.close()
    return data


@pytest.fixture
def corrupt_pdf_bytes() -> bytes:
    return b"%PDF-1.7\nthis is not a real PDF object structure\n%%EOF"


@pytest.fixture
def client() -> TestClient:
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def test_settings() -> Settings:
    from dataclasses import replace

    return replace(get_settings(), translation_max_input_tokens=6)
