"""API-level tests using mocked translation models (no real downloads)."""

from __future__ import annotations

from dataclasses import replace

from app.config import get_settings
from app.routes import pdf_routes, translation_routes
from app.services.translation_service import TranslationService

from .test_translation_unit import FakeEngine


def patched_client(client, monkeypatch, max_tokens: int = 8, engine=None):
    settings = replace(
        get_settings(),
        translation_max_input_tokens=max_tokens,
        translation_max_new_tokens=64,
        translation_num_beams=1,
    )
    service = TranslationService(engine=engine or FakeEngine(), settings=settings)
    monkeypatch.setattr(pdf_routes, "get_translation_service", lambda: service)
    return client, service


def upload(content: bytes, name: str = "sample.pdf"):
    return {"file": (name, content, "application/pdf")}


def test_health_and_model_status(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/health").json()["status"] == "ok"

    status = client.get("/api/translation/status").json()
    assert status["provider"] == "nllb"
    assert status["directions"] == ["ne_to_en", "en_to_ne"]
    assert status["loaded"] is False
    verifier_status = client.get("/api/translation/verification/status")
    assert verifier_status.status_code == 200
    assert verifier_status.json()["enabled"] is False

    models_response = client.get("/v1/models")
    assert models_response.status_code == 200
    models = models_response.json()
    assert models["object"] == "list"
    assert isinstance(models["data"], list)
    if status["dependencies_available"]:
        assert [model["id"] for model in models["data"]] == [status["model"]]
        assert models["data"][0]["object"] == "model"
        assert models["data"][0]["root"] == status["model"]
    else:
        assert models["data"] == []


def test_text_translation_endpoint(client, monkeypatch):
    settings = replace(
        get_settings(),
        translation_max_input_tokens=8,
        translation_max_new_tokens=64,
        translation_num_beams=1,
    )
    service = TranslationService(engine=FakeEngine(), settings=settings)
    monkeypatch.setattr(translation_routes, "get_translation_service", lambda: service)

    response = client.post(
        "/api/translation/text",
        json={"text": "नमस्ते संसार।", "direction": "ne_to_en"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["direction"] == "ne_to_en"
    assert data["status"] == "success"
    assert "ne_to_en" in data["translated_text"]
    assert data["original_text"] == "नमस्ते संसार।"


def test_text_translation_endpoint_rejects_invalid_direction(client):
    response = client.post(
        "/api/translation/text",
        json={"text": "Hello", "direction": "fr_to_en"},
    )
    assert response.status_code == 422


def test_extract_multipage_pdf(client, multipage_pdf_bytes):
    response = client.post(
        "/api/pdf/extract", files=upload(multipage_pdf_bytes, "three.pdf")
    )

    assert response.status_code == 200
    data = response.json()
    assert data["total_pages"] == 3
    assert data["pages_with_text"] == 3
    assert data["status"] == "success"
    assert "Page one" in data["extracted_text"]
    assert "Page three" in data["extracted_text"]
    assert [page["page_number"] for page in data["pages"]] == [1, 2, 3]
    assert all(page["requires_ocr"] is False for page in data["pages"])


def test_translate_multipage_pdf(client, monkeypatch, multipage_pdf_bytes):
    client, _ = patched_client(client, monkeypatch)

    response = client.post(
        "/api/pdf/translate",
        files=upload(multipage_pdf_bytes, "three.pdf"),
        data={"direction": "en_to_ne"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["direction"] == "en_to_ne"
    assert data["total_pages"] == 3
    assert data["translation_status"] == "success"
    assert data["pages_translated"] == 3
    assert "en_to_ne" in data["translated_text"]
    assert "Page one" in data["original_text"]
    assert all(page["translation_status"] == "success" for page in data["pages"])


def test_translate_nepali_pdf_to_english(
    client, monkeypatch, nepali_pdf_bytes
):
    client, _ = patched_client(client, monkeypatch)

    response = client.post(
        "/api/pdf/translate",
        files=upload(nepali_pdf_bytes, "nepali.pdf"),
        data={"direction": "ne_to_en"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["direction"] == "ne_to_en"
    assert "नमस्ते" in data["original_text"]
    assert "ne_to_en" in data["translated_text"]
    assert data["translation_status"] == "success"


def test_translation_failure_still_returns_original_text(
    client, monkeypatch, nepali_pdf_bytes
):
    client, _ = patched_client(
        client, monkeypatch, engine=FakeEngine(load_error="fake model is unavailable")
    )

    response = client.post(
        "/api/pdf/translate",
        files=upload(nepali_pdf_bytes, "nepali.pdf"),
        data={"direction": "ne_to_en"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["translation_status"] == "failed"
    assert "नमस्ते" in data["original_text"]
    assert data["translated_text"] == ""
    assert data["translation_error"] and "fake model" in data["translation_error"]
    assert "नमस्ते" in data["pages"][0]["original_text"]


def test_mixed_nepali_english_pdf(client, monkeypatch, mixed_pdf_bytes):
    client, _ = patched_client(client, monkeypatch)

    extract = client.post("/api/pdf/extract", files=upload(mixed_pdf_bytes, "mixed.pdf"))
    assert extract.status_code == 200
    assert "नमस्ते" in extract.json()["extracted_text"]
    assert "Hello" in extract.json()["extracted_text"]

    translate = client.post(
        "/api/pdf/translate",
        files=upload(mixed_pdf_bytes, "mixed.pdf"),
        data={"direction": "ne_to_en"},
    )
    assert translate.status_code == 200
    assert translate.json()["translation_status"] == "success"


def test_pdf_with_no_selectable_text_reports_ocr(client, monkeypatch, blank_pdf_bytes):
    client, _ = patched_client(client, monkeypatch)

    extract = client.post("/api/pdf/extract", files=upload(blank_pdf_bytes, "scan.pdf"))
    assert extract.status_code == 200
    assert extract.json()["status"] == "no_selectable_text"
    assert extract.json()["pages_requiring_ocr"] == 1

    translate = client.post(
        "/api/pdf/translate",
        files=upload(blank_pdf_bytes, "scan.pdf"),
        data={"direction": "ne_to_en"},
    )
    assert translate.status_code == 200
    data = translate.json()
    assert data["translation_status"] == "no_text"
    assert data["pages"][0]["translation_status"] == "ocr_required"
    assert any("OCR" in warning for warning in data["warnings"])


def test_invalid_pdf_is_rejected(client, corrupt_pdf_bytes):
    response = client.post(
        "/api/pdf/extract", files=upload(corrupt_pdf_bytes, "broken.pdf")
    )
    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


def test_non_pdf_extension_is_rejected(client, multipage_pdf_bytes):
    response = client.post(
        "/api/pdf/extract", files=upload(multipage_pdf_bytes, "notes.txt")
    )
    assert response.status_code == 400
    assert ".pdf" in response.json()["detail"]


def test_encrypted_pdf_is_rejected(client, encrypted_pdf_bytes):
    response = client.post(
        "/api/pdf/extract", files=upload(encrypted_pdf_bytes, "locked.pdf")
    )
    assert response.status_code == 422
    assert "password" in response.json()["detail"].lower()


def test_invalid_translation_direction(client, multipage_pdf_bytes):
    response = client.post(
        "/api/pdf/translate",
        files=upload(multipage_pdf_bytes),
        data={"direction": "hindi_to_english"},
    )
    assert response.status_code == 422
    assert "ne_to_en" in response.json()["detail"]


def test_file_too_large_is_rejected_before_parsing(client, monkeypatch, multipage_pdf_bytes):
    small_limit = replace(get_settings(), max_pdf_bytes=100)
    monkeypatch.setattr(pdf_routes, "get_settings", lambda: small_limit)

    response = client.post(
        "/api/pdf/extract", files=upload(multipage_pdf_bytes, "large.pdf")
    )
    assert response.status_code == 413
    assert "25" not in response.json()["detail"]
    assert "too large" in response.json()["detail"].lower()
