"""Tests for remote Gemini verification without making network requests."""

from __future__ import annotations

import io
import json
import urllib.error
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.config import get_settings
from app.services.verification_service import (
    GeminiVerificationProvider,
    VerificationError,
    VerificationService,
    _parse_batch_output,
)


class FakeProvider:
    name = "gemini"
    model_id = "gemini-3.8-flash"

    def __init__(self, respond):
        self.respond = respond
        self.calls = []

    def status(self):
        return {"configured": True}

    def verify_batch(self, items, context, terminology):
        self.calls.append((items, context, terminology))
        return {
            item["element_id"]: self.respond(item)
            for item in items
        }


def make_element(element_id: str, source: str, initial: str):
    return SimpleNamespace(
        id=element_id,
        content=source,
        translated_text=initial,
        initial_translation=initial,
        verification=None,
        translation_status="success",
    )


def make_service(provider, **overrides):
    settings = replace(
        get_settings(),
        verification_enabled=True,
        verification_provider="gemini",
        verification_model="gemini-3.8-flash",
        verification_api_key="not-a-real-key",
        verification_batch_size=2,
        verification_min_confidence=0.85,
        verification_unload_primary=False,
        **overrides,
    )
    return VerificationService(settings, provider=provider)


def answer(
    item,
    translation=None,
    verdict="approved",
    confidence=0.98,
    issues=None,
    legal_risk=False,
):
    return {
        "verdict": verdict,
        "translation": translation or item["initial_translation"],
        "issues": issues or [],
        "confidence": confidence,
        "correction_reason": "Corrected meaning and grammar.",
        "legal_risk": legal_risk,
    }


def make_layout(*elements):
    return SimpleNamespace(
        pages=[SimpleNamespace(page_number=1, elements=list(elements))],
        metadata={"terminology": []},
    )


def test_ne_to_en_verification_accepts_english_candidate():
    element = make_element(
        "p1-e1",
        "नेपालको राजधानी काठमाडौं हो",
        "The capital of Nepal is Kathmandu.",
    )
    provider = FakeProvider(lambda item: answer(item))
    layout = make_layout(element)
    layout.direction = "ne_to_en"

    summary = make_service(provider).verify_layout(layout)

    assert summary["status"] == "passed"
    assert element.verification["status"] == "passed"


def test_ne_to_en_verification_flags_untranslated_devanagari():
    element = make_element(
        "p1-e1",
        "नेपालको राजधानी काठमाडौं हो",
        "नेपालको राजधानी काठमाडौं हो",
    )
    provider = FakeProvider(lambda item: answer(item))
    layout = make_layout(element)
    layout.direction = "ne_to_en"

    summary = make_service(provider).verify_layout(layout)

    assert summary["status"] == "needs_review"
    assert element.verification["status"] == "needs_review"
    assert any(
        "untranslated Devanagari" in issue
        for issue in element.verification["issues"]
    )


def test_approved_translation_is_recorded_separately_from_nllb():
    element = make_element("p1-e1", "This is beautiful.", "यो सुन्दर छ।")
    provider = FakeProvider(lambda item: answer(item))
    layout = make_layout(element)

    summary = make_service(provider).verify_layout(layout)

    assert summary["status"] == "passed"
    assert element.initial_translation == "यो सुन्दर छ।"
    assert element.translated_text == element.initial_translation
    assert element.verification["status"] == "passed"
    assert element.verification["verified_translation"] == element.initial_translation


def test_verification_can_be_disabled_without_calling_the_provider():
    element = make_element("p1-e1", "This is beautiful.", "यो सुन्दर छ।")
    provider = FakeProvider(lambda item: answer(item))
    settings = replace(
        get_settings(),
        verification_enabled=False,
        verification_provider="gemini",
        verification_api_key="not-a-real-key",
    )

    summary = VerificationService(settings, provider=provider).verify_layout(
        make_layout(element)
    )

    assert summary["status"] == "disabled"
    assert provider.calls == []
    assert element.translated_text == element.initial_translation


def test_flash_lite_is_used_only_when_explicitly_configured():
    settings = replace(
        get_settings(),
        verification_model="gemini-3.1-flash-lite",
        verification_api_key="not-a-real-key",
    )

    provider = GeminiVerificationProvider(settings)

    assert provider.model_id == "gemini-3.1-flash-lite"


def test_confident_grammar_correction_is_used_and_original_is_retained():
    initial = "बैठक १२ जुन २०२४ मा छ।"
    corrected = "बैठक १२ जुन २०२४ मा हुनेछ।"
    element = make_element(
        "p1-e1", "The meeting will be held on 12 June 2024.", initial
    )
    provider = FakeProvider(
        lambda item: answer(item, corrected, verdict="corrected")
    )

    summary = make_service(provider).verify_layout(make_layout(element))

    assert summary["corrected"] == 1
    assert element.initial_translation == initial
    assert element.translated_text == corrected
    assert element.verification["verified_translation"] == corrected


def test_numeric_mismatch_is_saved_as_suggestion_not_applied():
    initial = "बजेट १,००० NPR मा १०% वृद्धि भयो।"
    bad = "बजेट ९०० NPR मा १२% वृद्धि भयो।"
    element = make_element(
        "p1-e1", "Budget 1,000 NPR increased by 10%.", initial
    )
    provider = FakeProvider(
        lambda item: answer(item, bad, verdict="corrected")
    )

    summary = make_service(provider).verify_layout(make_layout(element))

    assert summary["needs_review"] == 1
    assert element.translated_text == initial
    assert element.verification["proposed_translation"] == bad
    assert any("numeric value" in issue for issue in element.verification["issues"])


def test_date_month_change_is_not_applied():
    initial = "मिति: ३ डिसेम्बर २०२६"
    bad = "मिति: ३ नोभेम्बर २०२६"
    element = make_element("p1-e1", "Date: 3 December 2026", initial)
    provider = FakeProvider(
        lambda item: answer(item, bad, verdict="corrected")
    )

    make_service(provider).verify_layout(make_layout(element))

    assert element.translated_text == initial
    assert element.verification["status"] == "needs_review"
    assert any("Date month" in issue for issue in element.verification["issues"])


def test_complete_correction_can_restore_a_missing_sentence():
    initial = "भाडावालाले भाडा तिर्नुपर्छ।"
    corrected = "भाडावालाले भाडा तिर्नुपर्छ। भाडावालाले एकाइ सफा राख्नुपर्छ।"
    element = make_element(
        "p1-e1",
        "The tenant must pay rent. The tenant must keep the unit clean.",
        initial,
    )
    provider = FakeProvider(
        lambda item: answer(item, corrected, verdict="corrected")
    )

    summary = make_service(provider).verify_layout(make_layout(element))

    assert summary["corrected"] == 1
    assert element.translated_text == corrected
    assert element.initial_translation == initial


def test_legal_correction_requires_human_review_even_when_confident():
    initial = "भाडावालाले भाडा तिर्नुपर्छ।"
    proposal = "किरायेदारले भाडा भुक्तानी गर्नुपर्नेछ।"
    element = make_element("p1-e1", "The tenant shall pay rent.", initial)
    provider = FakeProvider(
        lambda item: answer(item, proposal, verdict="corrected", confidence=0.99)
    )

    make_service(provider).verify_layout(make_layout(element))

    assert element.translated_text == initial
    assert element.verification["status"] == "needs_review"
    assert element.verification["proposed_translation"] == proposal
    assert "Legal language requires human review." in element.verification["issues"]


def test_possible_proper_name_change_is_not_applied():
    initial = "काठमाडौं नेपालमा छ।"
    proposal = "पोखरा नेपालमा छ।"
    element = make_element("p1-e1", "Kathmandu is in Nepal.", initial)
    provider = FakeProvider(
        lambda item: answer(item, proposal, verdict="corrected")
    )

    make_service(provider).verify_layout(make_layout(element))

    assert element.translated_text == initial
    assert element.verification["status"] == "needs_review"
    assert any("Possible proper name" in issue for issue in element.verification["issues"])


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("quota_exhausted", "Gemini free-tier quota is exhausted."),
        ("network_error", "Gemini network request failed."),
        ("invalid_response", "Gemini returned invalid JSON."),
    ],
)
def test_provider_failures_preserve_translation_without_failing_job(code, message):
    initial = "नेपाल सुन्दर छ।"
    element = make_element("p1-e1", "Nepal is beautiful.", initial)

    class FailedProvider(FakeProvider):
        def verify_batch(self, items, context, terminology):
            raise VerificationError(code, message)

    summary = make_service(FailedProvider(None)).verify_layout(make_layout(element))

    assert summary["status"] == code
    assert summary["failed"] == 1
    assert element.translated_text == initial
    assert element.verification["failure_code"] == code


def test_low_confidence_translation_is_not_auto_applied():
    initial = "नेपाल सुन्दर छ।"
    proposal = "नेपाल रमणीय छ।"
    element = make_element("p1-e1", "Nepal is beautiful.", initial)
    provider = FakeProvider(
        lambda item: answer(
            item, proposal, verdict="corrected", confidence=0.5
        )
    )

    make_service(provider).verify_layout(make_layout(element))

    assert element.translated_text == initial
    assert element.verification["status"] == "needs_review"
    assert element.verification["proposed_translation"] == proposal


def test_batches_and_bounded_cache_avoid_duplicate_requests():
    elements = [
        make_element(f"p1-e{index}", f"Source {index}.", f"अनुवाद {index}।")
        for index in range(1, 4)
    ]
    provider = FakeProvider(lambda item: answer(item))
    service = make_service(provider)
    layout = make_layout(*elements)

    service.verify_layout(layout)
    assert len(provider.calls) == 2
    service.verify_layout(layout)
    assert len(provider.calls) == 2


def test_quota_failure_stops_remaining_batches():
    elements = [
        make_element(f"p1-e{index}", f"Source {index}.", f"अनुवाद {index}।")
        for index in range(1, 4)
    ]

    class QuotaProvider(FakeProvider):
        def verify_batch(self, items, context, terminology):
            self.calls.append((items, context, terminology))
            raise VerificationError("quota_exhausted", "Quota exhausted.")

    provider = QuotaProvider(None)
    summary = make_service(provider).verify_layout(make_layout(*elements))

    assert len(provider.calls) == 1
    assert summary["failed"] == 3
    assert [element.translated_text for element in elements] == [
        element.initial_translation for element in elements
    ]


def test_invalid_structured_json_is_rejected():
    with pytest.raises(VerificationError, match="invalid JSON"):
        _parse_batch_output("{not json", {"p1-e1"})


def test_missing_or_duplicate_element_ids_are_rejected():
    response = json.dumps(
        {
            "results": [
                {
                    "element_id": "unexpected",
                    "verdict": "approved",
                    "translation": "नेपाल सुन्दर छ।",
                    "issues": [],
                    "confidence": 0.96,
                    "correction_reason": "",
                    "legal_risk": False,
                }
            ]
        }
    )

    with pytest.raises(VerificationError, match="unknown element IDs"):
        _parse_batch_output(response, {"p1-e1"})


def test_verification_request_includes_context_and_terminology_hints():
    element = make_element("p1-e1", "Budget Item", "बजेटको बिन्दु")
    provider = FakeProvider(
        lambda item: answer(item, "बजेट शीर्षक", verdict="corrected")
    )
    layout = make_layout(element)

    summary = make_service(provider).verify_layout(layout)

    assert summary["corrected"] == 1
    assert element.translated_text == "बजेट शीर्षक"
    items, _context, terminology = provider.calls[0]
    request = items[0]
    assert "budget" in request["context_tags"]
    assert "table" in request["context_tags"]
    assert any("बजेट शीर्षक" in hint for hint in request["terminology"])
    assert any("बजेट शीर्षक" in hint for hint in terminology)


def _http_error(code: int, message: str):
    body = json.dumps({"error": {"message": message}}).encode("utf-8")
    return urllib.error.HTTPError(
        "https://generativelanguage.googleapis.com/",
        code,
        "API error",
        {"Retry-After": "30"},
        io.BytesIO(body),
    )


@pytest.mark.parametrize(
    ("http_code", "message", "expected_code"),
    [
        (429, "Daily quota exceeded", "quota_exhausted"),
        (429, "Requests per minute limit", "rate_limited"),
        (404, "Unknown model", "model_unavailable"),
    ],
)
def test_gemini_http_errors_are_classified_without_model_fallback(
    monkeypatch, http_code, message, expected_code
):
    from app.services import verification_service

    settings = replace(
        get_settings(),
        verification_model="gemini-3.8-flash",
        verification_api_key="not-a-real-key",
    )
    provider = GeminiVerificationProvider(settings)

    def fail_request(*_args, **_kwargs):
        raise _http_error(http_code, message)

    monkeypatch.setattr(verification_service.urllib.request, "urlopen", fail_request)
    item = {
        "element_id": "p1-e1",
        "original_text": "The date is 3 December 2026.",
        "initial_translation": "मिति ३ डिसेम्बर २०२६ हो।",
    }

    with pytest.raises(VerificationError) as exc:
        provider.verify_batch([item], "", [])

    assert exc.value.code == expected_code
    assert provider.model_id == "gemini-3.8-flash"


def test_gemini_request_uses_structured_json_and_backend_header(monkeypatch):
    from app.services import verification_service

    response_text = json.dumps(
        {
            "results": [
                {
                    "element_id": "p1-e1",
                    "verdict": "approved",
                    "translation": "नेपाल सुन्दर छ।",
                    "issues": [],
                    "confidence": 0.96,
                    "correction_reason": "",
                    "legal_risk": False,
                }
            ]
        },
        ensure_ascii=False,
    )
    api_response = json.dumps(
        {
            "candidates": [
                {"content": {"parts": [{"text": response_text}]}}
            ]
        },
        ensure_ascii=False,
    ).encode("utf-8")
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return api_response

    def succeed(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(verification_service.urllib.request, "urlopen", succeed)
    settings = replace(
        get_settings(),
        verification_model="gemini-3.8-flash",
        verification_api_key="not-a-real-key",
    )
    provider = GeminiVerificationProvider(settings)
    item = {
        "element_id": "p1-e1",
        "original_text": "Nepal is beautiful.",
        "initial_translation": "नेपाल सुन्दर छ।",
    }

    result = provider.verify_batch([item], "", [])
    payload = json.loads(captured["request"].data.decode("utf-8"))

    assert result["p1-e1"]["verdict"] == "approved"
    assert captured["request"].get_header("X-goog-api-key") == "not-a-real-key"
    assert payload["generationConfig"]["responseMimeType"] == "application/json"
    assert payload["generationConfig"]["responseSchema"]["type"] == "OBJECT"
    assert "serviceTier" not in payload["generationConfig"]
    assert captured["timeout"] == settings.verification_timeout_seconds


def test_gemini_network_failure_is_classified_and_not_retried(monkeypatch):
    from app.services import verification_service

    settings = replace(
        get_settings(),
        verification_model="gemini-3.8-flash",
        verification_api_key="not-a-real-key",
    )
    provider = GeminiVerificationProvider(settings)
    calls = []

    def fail_request(*_args, **_kwargs):
        calls.append(True)
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(verification_service.urllib.request, "urlopen", fail_request)
    item = {
        "element_id": "p1-e1",
        "original_text": "This is a test.",
        "initial_translation": "यो परीक्षण हो।",
    }

    with pytest.raises(VerificationError) as exc:
        provider.verify_batch([item], "", [])

    assert exc.value.code == "network_error"
    assert len(calls) == 1


def test_unconfigured_key_is_reported_per_element_and_keeps_translation():
    element = make_element("p1-e1", "Nepal is beautiful.", "नेपाल सुन्दर छ।")
    settings = replace(
        get_settings(),
        verification_enabled=True,
        verification_provider="gemini",
        verification_api_key=None,
        verification_unload_primary=True,
    )
    service = VerificationService(settings)
    released = []

    summary = service.verify_layout(
        make_layout(element), release_primary=lambda: released.append(True)
    )

    assert summary["status"] == "not_configured"
    assert summary["failed"] == 1
    assert released == []
    assert element.translated_text == element.initial_translation
    assert element.verification["failure_code"] == "not_configured"


def test_local_provider_is_rejected_without_loading_another_model():
    settings = replace(
        get_settings(),
        verification_enabled=True,
        verification_provider="local",
        verification_model="local/test-verifier",
    )
    service = VerificationService(settings)
    assert service.provider is None
    assert service.status()["configured"] is False
    assert "Unsupported verification provider" in service.status()["detail"]
