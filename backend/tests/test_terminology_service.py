"""Tests for the context-aware terminology catalogue.

These tests use the real terminology catalogue but never load a translation
model.  They prove that terminology is applied only when the English source
supports it and that protected values are not changed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services.terminology_service import (
    apply_terminology,
    build_terminology_metadata,
    infer_contexts,
    terminology_prompt,
)
from app.services.translation_service import _normalise_translated_text


@pytest.mark.parametrize(
    ("source", "model_output", "expected"),
    [
        ("Budget Item", "बजेटको बिन्दु", "बजेट शीर्षक"),
        ("Expected Output", "अपेक्षित उत्पादन", "अपेक्षित उपलब्धि"),
        (
            "Approved needs assessment",
            "अनुमोदित आवश्यकता मूल्यांकन",
            "स्वीकृत आवश्यकता मूल्याङ्कन",
        ),
        (
            "Three facilities upgraded",
            "तीनवटा सुविधाहरू स्तरोन्नति गरिएका छन्",
            "तीन सुविधाको स्तरोन्नति",
        ),
        (
            "Local teams trained",
            "स्थानीय टोलीलाई प्रशिक्षण",
            "स्थानीय टोलीहरू प्रशिक्षित",
        ),
        (
            "Monitoring and reporting",
            "अनुगमन र रिपोर्टिङ",
            "अनुगमन र प्रतिवेदन",
        ),
    ],
)
def test_exact_table_labels_use_preferred_terminology(
    source: str, model_output: str, expected: str
):
    assert apply_terminology(source, model_output) == expected


def test_exact_label_preserves_trailing_punctuation():
    assert apply_terminology("Budget Item:", "बजेटको बिन्दु") == "बजेट शीर्षक:"


def test_terminology_is_not_applied_without_the_source_phrase():
    source = "The team discussed the item."
    model_output = "बजेटको बिन्दु राम्रो छ।"

    assert apply_terminology(source, model_output) == model_output


def test_ambiguous_clause_requires_matching_context():
    source = "documented and"
    model_output = "दस्तावेज र"

    assert apply_terminology(source, model_output, contexts={"admin"}) == model_output
    assert (
        apply_terminology(source, model_output, contexts={"legal"})
        == "अभिलेखमा राखी"
    )


def test_financial_instruction_keeps_threshold_and_approval_order():
    source = (
        "Any change exceeding 10% of an approved budget line must be documented "
        "and authorized before the expense is made."
    )
    model_output = (
        "अनुमोदित बजेट लाइनको १०% भन्दा बढीको कुनै पनि परिवर्तन खर्च गर्नु अघि "
        "दस्तावेज र स्वीकृति दिनुपर्नेछ।"
    )

    corrected = apply_terminology(source, model_output)

    assert corrected == (
        "स्वीकृत बजेट शीर्षकको रकममा १०% भन्दा बढी परिवर्तन गर्नुपरेमा "
        "खर्च गर्नुअघि त्यसलाई अभिलेखमा राखी सम्बन्धित निकायबाट "
        "स्वीकृति लिनुपर्छ।"
    )
    assert "१०%" in corrected
    assert "10%" not in corrected


def test_financial_instruction_inside_a_longer_paragraph_is_corrected():
    source = (
        "Review progress every two weeks. Any change exceeding 10% of an "
        "approved budget line must be documented and authorized before the "
        "expense is made."
    )
    model_output = (
        "प्रत्येक दुई हप्तामा प्रगति समीक्षा गर्नेछ। अनुमोदित बजेट लाइनको "
        "१०% भन्दा बढीको कुनै पनि परिवर्तन खर्च गर्नु अघि दस्तावेज र "
        "स्वीकृति दिनुपर्नेछ।"
    )

    corrected = apply_terminology(source, model_output)

    assert corrected.endswith(
        "स्वीकृत बजेट शीर्षकको रकममा १०% भन्दा बढी परिवर्तन गर्नुपरेमा "
        "खर्च गर्नुअघि त्यसलाई अभिलेखमा राखी सम्बन्धित निकायबाट "
        "स्वीकृति लिनुपर्छ।"
    )
    assert "१०%" in corrected


def test_split_financial_instruction_is_improved_without_changing_numbers():
    first_source = (
        "review progress every two weeks. Any change exceeding 10% of an "
        "approved budget line must be documented and"
    )
    first_output = (
        "प्रत्येक दुई हप्तामा प्रगति समीक्षा गर्नेछ। अनुमोदित बजेट लाइनको "
        "१०% भन्दा बढीको कुनै पनि परिवर्तन खर्च गर्नु अघि दस्तावेज र"
    )
    second_source = "authorized before the expense is made."
    second_output = "स्वीकृति दिनुपर्नेछ।"

    first = apply_terminology(first_source, first_output)
    second = apply_terminology(second_source, second_output)

    assert "स्वीकृत बजेट शीर्षक" in first
    assert "अभिलेखमा राखी" in first
    assert "१०%" in first
    assert second == "स्वीकृति लिनुपर्छ।"


def test_natural_phrasing_for_residents_needs():
    source = "results respond to residents' needs."
    model_output = "परिणामहरू बासिन्दाहरूको आवश्यकतालाई जवाफ दिन्छ।"

    corrected = apply_terminology(source, model_output)

    assert "आवश्यकताअनुसार हुन्छ" in corrected
    assert "जवाफ दिन्छ" not in corrected


def test_terminology_does_not_rewrite_protected_values():
    source = "Budget 1,000,000 NPR increased by 10% on 3 December 2026."
    model_output = "बजेट १,०००,००० NPR मा १०% वृद्धि भयो।"

    corrected = _normalise_translated_text(source, model_output, "en_to_ne")

    for value in ("१,०००,०००", "१०%", "NPR"):
        assert value in corrected


def test_illustrative_note_and_authority_are_naturalised():
    source = (
        "IMPORTANT NOTE All figures in this sample document are illustrative. "
        "Final activities, costs and dates must be confirmed by the responsible "
        "authority."
    )
    model_output = (
        "महत्वपूर्ण नोट यस नमूना कागजातमा सबै आँकडा चित्रणात्मक छन्। अन्तिम "
        "गतिविधिहरू, लागतहरू र मितिहरू जिम्मेवार प्राधिकरणले पुष्टि गर्नुपर्दछ।"
    )

    corrected = apply_terminology(source, model_output)

    assert "उदाहरणका लागि मात्र हुन्" in corrected
    assert "जिम्मेवार निकायले पुष्टि" in corrected


def test_duplicated_sample_document_clause_is_collapsed():
    source = "IMPORTANT NOTE All figures in this sample document are illustrative."
    model_output = (
        "महत्वपूर्ण नोट यस नमूना कागजातमा यस नमूना कागजातमा सबै आँकडा "
        "चित्रणात्मक छन्।"
    )

    corrected = apply_terminology(source, model_output)

    assert corrected == (
        "महत्वपूर्ण नोट यस नमूना कागजातमा सबै आँकडा उदाहरणका लागि मात्र हुन्।"
    )


def test_illustrative_note_uses_the_model_variant_with_tathyanka():
    source = "IMPORTANT NOTE All figures in this sample document are illustrative."
    model_output = (
        "महत्वपूर्ण नोट यस नमूना कागजातमा सबै तथ्याङ्कहरू चित्रणात्मक छन्।"
    )

    corrected = apply_terminology(source, model_output)

    assert corrected == (
        "महत्वपूर्ण नोट सबै आँकडा उदाहरणका लागि मात्र हुन्।"
    )


def test_illustrative_note_requires_the_full_source_clause():
    source = "All figures were checked."
    model_output = "सबै आँकडा जाँचिए।"

    assert apply_terminology(source, model_output) == model_output


def test_context_inference_and_prompt_hints():
    assert "budget" in infer_contexts("Budget Item")
    hints = terminology_prompt("Budget Item", {"budget", "table"})
    assert any("बजेट शीर्षक" in hint for hint in hints)


def test_document_terminology_metadata_is_built_from_elements():
    layout = SimpleNamespace(
        pages=[
            SimpleNamespace(
                elements=[
                    SimpleNamespace(content="Budget Item"),
                    SimpleNamespace(content="Expected Output"),
                    SimpleNamespace(content="ordinary sentence"),
                ]
            )
        ]
    )

    metadata = build_terminology_metadata(layout)

    assert any("Budget Item" in item and "बजेट शीर्षक" in item for item in metadata)
    assert any(
        "Expected Output" in item and "अपेक्षित उपलब्धि" in item
        for item in metadata
    )


@pytest.mark.parametrize(
    ("source", "model_output", "expected"),
    [
        ("नगरपालिका", "township", "Municipality"),
        ("जिल्ला", "district", "District"),
        ("निवेदन:", "application:", "Application:"),
        ("हस्ताक्षर", "sign", "Signature"),
        ("बजेट", "budget", "Budget"),
        ("कुल जम्मा", "grand total", "Total"),
        ("प्रमाणपत्र", "certificate", "Certificate"),
    ],
)
def test_nepali_to_english_exact_labels_use_preferred_terminology(
    source: str, model_output: str, expected: str
):
    assert apply_terminology(source, model_output, direction="ne_to_en") == expected


def test_nepali_to_english_does_not_apply_english_catalogue():
    # The English->Nepali entry must not leak into the Nepali->English pass.
    assert (
        apply_terminology("Budget Item", "बजेटको बिन्दु", direction="ne_to_en")
        == "बजेटको बिन्दु"
    )


def test_nepali_to_english_converts_numbering_and_preserves_punctuation():
    assert (
        apply_terminology("१. नगरपालिका", "1. township", direction="ne_to_en")
        == "1. Municipality"
    )
    assert (
        apply_terminology("नाम:", "name:", direction="ne_to_en") == "Name:"
    )


def test_letter_number_line_rebuilds_a_hallucinated_translation():
    source = "पत्र संख्या: २०८१/०५/१२"
    hallucinated = (
        'What is the meaning of the words "the Kingdom of God"? 2081 05 12'
    )
    assert (
        _normalise_translated_text(source, hallucinated, "ne_to_en")
        == "Letter No.: 2081/05/12"
    )


def test_date_label_line_is_rebuilt_with_target_digits():
    assert (
        _normalise_translated_text("मिति: २०८१/०५/१२", "date: 2081/05/12", "ne_to_en")
        == "Date: 2081/05/12"
    )


def test_label_with_devanagari_prose_is_left_to_the_model():
    assert (
        _normalise_translated_text(
            "विषय: बजेट स्वीकृति", "subject: budget approval", "ne_to_en"
        )
        == "subject: budget approval"
    )


def test_nepali_terminology_prompt_uses_nepali_direction():
    hints = terminology_prompt("नगरपालिका", direction="ne_to_en")
    assert any("नगरपालिका => Municipality" in hint for hint in hints)
    assert not any("बजेट शीर्षक" in hint for hint in hints)


def test_nepali_document_terminology_metadata_uses_nepali_direction():
    layout = SimpleNamespace(
        pages=[
            SimpleNamespace(
                elements=[
                    SimpleNamespace(content="नगरपालिका"),
                    SimpleNamespace(content="प्रतिवेदन"),
                ]
            )
        ]
    )

    metadata = build_terminology_metadata(layout, direction="ne_to_en")

    assert any("नगरपालिका => Municipality" in item for item in metadata)
    assert any("प्रतिवेदन => Report" in item for item in metadata)
