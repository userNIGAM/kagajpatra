"""Manual real-model integration test.

This test downloads/loads the configured NLLB checkpoint and performs genuine
CPU inference.  It is skipped by default because the first download is ~2.46 GB
and translation on a 2-core CPU is slow.

Run it explicitly with:

    KACHUWA_RUN_REAL_MODEL_TESTS=1 pytest -m integration -s -v

On Windows PowerShell:

    $env:KACHUWA_RUN_REAL_MODEL_TESTS="1"
    .\\venv\\Scripts\\python.exe -m pytest -m integration -s -v
"""

from __future__ import annotations

import os
import re

import pytest

from app.services.translation_service import TranslationService, _DEVANAGARI_RE

pytestmark = pytest.mark.integration

RUN_REAL = os.getenv("KACHUWA_RUN_REAL_MODEL_TESTS", "0").lower() in {"1", "true", "yes"}

NEPALI_SENTENCES = [
    "नमस्ते, मेरो नाम राम हो।",
    "काठमाडौं नेपालको राजधानी हो।",
    "बैठक १२ जुन २०२४ मा हुनेछ।",
    "This document mentions Rs. 25,000 and the address Kathmandu, Nepal.",
]

ENGLISH_SENTENCES = [
    "Hello, my name is Ram.",
    "Kathmandu is the capital of Nepal.",
    "The meeting is scheduled for 12 June 2024.",
    "The amount is NPR 25,000 and the address is Kathmandu, Nepal.",
]


@pytest.mark.skipif(not RUN_REAL, reason="Set KACHUWA_RUN_REAL_MODEL_TESTS=1 to run real-model tests.")
def test_real_model_translates_both_directions():
    service = TranslationService()
    assert service.provider_name == "nllb"

    ne_to_en = service.translate_text("\n".join(NEPALI_SENTENCES[:3]), "ne_to_en")
    print("\nNE -> EN:", ascii(ne_to_en.text))
    assert ne_to_en.status == "success", ne_to_en.error
    assert ne_to_en.text.strip()
    assert not _DEVANAGARI_RE.search(ne_to_en.text), (
        "Nepali-to-English output still contains Devanagari characters."
    )
    assert "2024" in ne_to_en.text, "The numeric date was not preserved."

    en_to_ne = service.translate_text("\n".join(ENGLISH_SENTENCES[:3]), "en_to_ne")
    print("EN -> NE:", ascii(en_to_ne.text))
    assert en_to_ne.status == "success", en_to_ne.error
    assert en_to_ne.text.strip()
    assert _DEVANAGARI_RE.search(en_to_ne.text), (
        "English-to-Nepali output contains no Devanagari characters."
    )
    assert re.search(r"\d", en_to_ne.text), "Digits in the date were not preserved."

    print("MODEL:", service.model_name)
    print("CHUNKS:", ne_to_en.chunk_count, en_to_ne.chunk_count)
