"""Fast unit tests for translation orchestration (model is mocked)."""

from __future__ import annotations

import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.config import get_settings
from app.services.pdf_extractor import ExtractedPage
from app.services.translation_service import (
    Chunk,
    ChunkResult,
    InvalidDirectionError,
    ModelLoadError,
    _clear_inherited_max_length,
    TranslationService,
    already_in_target_language,
    chunk_text,
    parse_direction,
    reassemble_chunks,
    _preserve_numeric_values,
)


class FakeEngine:
    """Deterministic fake engine: proves wiring, not translation quality."""

    provider_name = "fake"
    model_id = "fake-model"
    is_loaded = True

    def __init__(self, fail_contains: str | None = None, load_error: str | None = None):
        self.fail_contains = fail_contains
        self.load_error = load_error
        self.calls: list[tuple[str, str]] = []

    def ensure_loaded(self) -> None:
        if self.load_error:
            raise ModelLoadError(self.load_error)

    def count_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def translate(self, text: str, direction: str) -> str:
        self.calls.append((text, direction))
        if self.fail_contains and self.fail_contains in text:
            raise RuntimeError(f"fake failure on {self.fail_contains!r}")
        if direction == "ne_to_en":
            # A realistic target-language result must not echo the Nepali
            # source, otherwise PDF integrity checks correctly reject it.
            numbers = re.findall(r"[\d\u0966-\u096f]+(?:[.,/%-][\d\u0966-\u096f]+)*", text)
            suffix = " ".join(numbers)
            return f"[{direction}] English translation {suffix}".strip()
        return f"[{direction}] {text}"


@pytest.mark.parametrize(
    ("source", "translated", "expected"),
    [
        ("१क) प्रश्न २", "Question", "Question 1 2"),
        ("Question 1, 2 and 5", "Question", "Question 1, 2 5"),
    ],
)
def test_numeric_preservation_handles_nepali_and_arabic_digits(
    source: str, translated: str, expected: str
):
    assert _preserve_numeric_values(source, translated, "ne_to_en") == expected


def make_service(engine: FakeEngine | None = None, max_tokens: int = 6):
    settings = replace(
        get_settings(),
        translation_max_input_tokens=max_tokens,
        translation_max_new_tokens=64,
        translation_num_beams=1,
    )
    return TranslationService(engine=engine or FakeEngine(), settings=settings)


def test_nllb_model_generation_config_uses_new_tokens_not_inherited_length():
    generation_config = SimpleNamespace(max_length=200, max_new_tokens=768)
    model = SimpleNamespace(generation_config=generation_config)

    _clear_inherited_max_length(model)

    assert generation_config.max_length is None
    assert generation_config.max_new_tokens == 768


def test_non_horizontal_text_is_preserved_without_loading_the_model():
    engine = FakeEngine(load_error="model should not be loaded")
    service = make_service(engine)
    element = SimpleNamespace(
        id="p1-e1",
        content="CONFIDENTIAL",
        translated_text=None,
        translation_status="pending",
        translation_error=None,
        direction=(0.707, -0.707),
        notes=[],
    )

    summary = service.translate_elements([element], "en_to_ne")

    assert summary["translated"] == 0
    assert summary["skipped"] == 1
    assert engine.calls == []
    assert element.translated_text == element.content
    assert element.translation_status == "skipped"
    assert any("unsupported-orientation" in warning for warning in summary["warnings"])


def test_parse_direction_accepts_only_two_exact_values():
    assert parse_direction("ne_to_en") == "ne_to_en"
    assert parse_direction("en_to_ne") == "en_to_ne"
    with pytest.raises(InvalidDirectionError) as exc:
        parse_direction("hi_to_en")
    assert "ne_to_en" in str(exc.value) and "en_to_ne" in str(exc.value)


def test_chunking_does_not_truncate_large_text():
    sentences = [
        f"Sentence {index} carries fact number {1000 + index} that must survive."
        for index in range(40)
    ]
    text = "\n\n".join(" ".join(sentences[i : i + 5]) for i in range(0, 40, 5))
    chunks = chunk_text(text, max_tokens=10, count_tokens=lambda s: len(s.split()))

    assert len(chunks) > 4
    joined = " ".join(chunk.text for chunk in chunks)
    for index in range(40):
        assert f"Sentence {index} carries fact number {1000 + index}" in joined


def test_chunking_preserves_paragraph_boundaries_on_reassembly():
    text = "First paragraph has text.\n\nSecond paragraph has more text."
    chunks = chunk_text(text, max_tokens=100, count_tokens=lambda s: len(s.split()))
    assert len(chunks) == 2
    results = [ChunkResult(text=chunk.text, status="translated") for chunk in chunks]
    output = reassemble_chunks(chunks, results)
    assert "First paragraph has text." in output
    assert "Second paragraph has more text." in output
    assert "\n\n" in output


def test_ne_to_en_translation_with_fake_engine():
    engine = FakeEngine()
    service = make_service(engine)
    text = "नमस्ते संसार। काठमाडौं नेपालको राजधानी हो।"

    outcome = service.translate_text(text, "ne_to_en")

    assert outcome.status == "success"
    assert outcome.chunk_count >= 1
    assert "ne_to_en" in outcome.text
    assert engine.calls and all(direction == "ne_to_en" for _, direction in engine.calls)


def test_en_to_ne_translation_with_fake_engine():
    engine = FakeEngine()
    service = make_service(engine)
    text = "Kathmandu is the capital of Nepal. The meeting is on 12 June 2024."

    outcome = service.translate_text(text, "en_to_ne")

    assert outcome.status == "success"
    assert "en_to_ne" in outcome.text
    assert engine.calls and all(direction == "en_to_ne" for _, direction in engine.calls)


def test_translation_preserves_number_ranges_and_budget_share_label():
    class CollapsingEngine(FakeEngine):
        def translate(self, text: str, direction: str) -> str:
            self.calls.append((text, direction))
            translations = {
                "Week 1–2": "हप्ता १२",
                "Month 2–4": "महिना २४",
                "Month 5–6": "महिना ५६",
                "Share": "साझेदारी",
            }
            return "\n".join(translations[line] for line in text.splitlines())

    service = make_service(CollapsingEngine())
    cases = (
        ("Week 1–2", "हप्ता १–२"),
        ("Month 2–4", "महिना २–४"),
        ("Month 5–6", "महिना ५–६"),
        ("Share", "हिस्सा"),
    )

    for source, expected in cases:
        outcome = service.translate_text(source, "en_to_ne")
        assert outcome.status == "success"
        assert outcome.text == expected

    elements = [
        SimpleNamespace(
            id=f"element-{index}",
            content=source,
            translated_text=None,
            translation_status="pending",
            translation_error=None,
        )
        for index, (source, _expected) in enumerate(cases)
    ]
    summary = service.translate_elements(elements, "en_to_ne")

    assert summary["translated"] == len(cases)
    assert [element.translated_text for element in elements] == [
        expected for _source, expected in cases
    ]


def test_translation_improves_terms_and_preserves_critical_content():
    footer = (
        "Prepared for translation-engine testing | Contact: "
        "project.office@example.org | Telephone: +977-01-5550123"
    )
    accountability = (
        "•Strengthen accountability: Publish progress updates and maintain "
        "a documented expense register."
    )

    class QualityRegressionEngine(FakeEngine):
        def translate(self, text: str, direction: str) -> str:
            self.calls.append((text, direction))
            translations = {
                "Field Team": "मैदान टोली",
                "4. Indicative Budget": "४. सूचक बजेट",
                accountability: (
                    "•जिम्मेवारी बढाउनुः प्रगति अपडेटहरू प्रकाशित गर्नु र "
                    "दस्तावेजीकृत खर्च रजिस्टर कायम राख्नु।"
                ),
                footer: (
                    "अनुवाद-इन्जिन परीक्षणको लागि तयार छु । "
                    "सम्पर्कः project.office@example.org ।"
                ),
                "Document ID: CDP-2026-014": (
                    "कागजात आईडी: सीडीपी-2026-014"
                ),
                "Budget 1,000,000 NPR increased by 10%.": (
                    "बजेट 900,000 NPR मा 12% वृद्धि भयो।"
                ),
                "Date: 3 December 2026": "मिति: ५ डिसेम्बर २०२८",
                "Period: 3 December 2026 through 10 May 2028": (
                    "अवधि: २०२६ डिसेम्बर ३ देखि २०२८ मे १०"
                ),
            }
            return "\n".join(translations[line] for line in text.splitlines())

    service = make_service(QualityRegressionEngine(), max_tokens=100)
    cases = (
        ("Field Team", "क्षेत्रीय टोली"),
        ("4. Indicative Budget", "४. अनुमानित बजेट"),
        (
            accountability,
            "•जवाफदेहिता सुदृढ बनाउने: प्रगति अपडेटहरू प्रकाशित गर्नु र "
            "दस्तावेजीकृत खर्च रजिस्टर कायम राख्नु।",
        ),
        (
            footer,
            "अनुवाद इन्जिन परीक्षणका लागि तयार गरिएको | "
            "सम्पर्कः project.office@example.org "
            "| टेलिफोन: +977-01-5550123",
        ),
        (
            "Document ID: CDP-2026-014",
            "कागजात आईडी: CDP-2026-014",
        ),
        (
            "Budget 1,000,000 NPR increased by 10%.",
            "बजेट १,०००,००० NPR मा १०% वृद्धि भयो।",
        ),
        (
            "Date: 3 December 2026",
            "मिति: ३ डिसेम्बर २०२६",
        ),
        (
            "Period: 3 December 2026 through 10 May 2028",
            "अवधि: २०२६ डिसेम्बर ३ देखि २०२८ मे १०",
        ),
    )

    for source, expected in cases:
        outcome = service.translate_text(source, "en_to_ne")
        assert outcome.status == "success"
        assert outcome.text == expected

    batch_elements = [
        SimpleNamespace(
            id=f"quality-{index}",
            content=source,
            translated_text=None,
            translation_status="pending",
            translation_error=None,
        )
        for index, (source, _expected) in enumerate(cases)
    ]
    summary = service.translate_elements(batch_elements, "en_to_ne")

    assert summary["translated"] == len(cases)
    assert [element.translated_text for element in batch_elements] == [
        expected for _source, expected in cases
    ]


def test_empty_text_is_not_sent_to_the_model():
    engine = FakeEngine()
    service = make_service(engine)

    outcome = service.translate_text("   \n  ", "ne_to_en")

    assert outcome.status == "empty"
    assert outcome.text == ""
    assert engine.calls == []


def test_invalid_direction_is_rejected_by_service():
    service = make_service()
    with pytest.raises(InvalidDirectionError):
        service.translate_text("काठमाडौं", "ne_to_hindi")


def test_target_language_passthrough_and_mixed_text():
    assert already_in_target_language("Hello world.", "ne_to_en") is True
    assert already_in_target_language("नमस्ते संसार।", "en_to_ne") is True
    assert already_in_target_language("12 June 2024", "ne_to_en") is True
    assert already_in_target_language("नमस्ते Hello.", "ne_to_en") is False
    assert already_in_target_language("नमस्ते Hello.", "en_to_ne") is False


def test_failed_chunk_marks_page_as_failed_and_keeps_original():
    engine = FakeEngine(fail_contains="FAIL")
    service = make_service(engine)
    pages = [
        ExtractedPage(
            page_number=1,
            text="FAIL नमस्ते संसार। यो अनुवाद हुन सक्दैन।",
            requires_ocr=False,
            char_count=40,
        )
    ]

    batch = service.translate_pages(pages, "ne_to_en")

    assert batch.status == "failed"
    assert batch.untranslated_pages == [1]
    assert batch.pages[0].original_text == pages[0].text
    assert batch.pages[0].translated_text == ""
    assert batch.translation_error and "fake failure" in batch.translation_error


def test_model_load_failure_preserves_original_text():
    engine = FakeEngine(load_error="model files missing")
    service = make_service(engine)
    pages = [
        ExtractedPage(
            page_number=1,
            text="नमस्ते संसार।",
            requires_ocr=False,
            char_count=13,
        )
    ]

    batch = service.translate_pages(pages, "ne_to_en")

    assert batch.status == "failed"
    assert batch.translation_error and "model files missing" in batch.translation_error
    assert batch.pages[0].original_text == "नमस्ते संसार।"


def test_pages_without_text_report_ocr_not_translation():
    service = make_service()
    pages = [
        ExtractedPage(page_number=1, text="", requires_ocr=True, char_count=0),
    ]

    batch = service.translate_pages(pages, "ne_to_en")

    assert batch.status == "no_text"
    assert batch.pages[0].status == "ocr_required"
    assert "OCR" in batch.warnings[0]


def test_mixed_text_and_ocr_pages_are_reported_as_partial():
    service = make_service()
    pages = [
        ExtractedPage(
            page_number=1,
            text="नमस्ते संसार।",
            requires_ocr=False,
            char_count=13,
        ),
        ExtractedPage(page_number=2, text="", requires_ocr=True, char_count=0),
    ]

    batch = service.translate_pages(pages, "ne_to_en")

    assert batch.status == "partial"
    assert batch.pages_translated == 1
    assert batch.pages_requiring_ocr == 1
    assert batch.pages[1].status == "ocr_required"


def test_reassemble_rejects_mismatched_counts():
    with pytest.raises(ValueError):
        reassemble_chunks([Chunk("a")], [])
