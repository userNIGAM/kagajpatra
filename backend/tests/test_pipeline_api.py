"""API-level tests for layout analysis and background translation jobs."""

from __future__ import annotations

import io
import json
import time
from dataclasses import replace
from types import SimpleNamespace

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.config import get_settings
from app.services import job_service, ocr_service
from app.services.job_service import _translation_text_boxes
from app.services.translation_service import TranslationService

from .conftest import make_pdf
from .test_translation_unit import FakeEngine


def upload(content: bytes, name: str = "sample.pdf"):
    return {"file": (name, content, "application/pdf")}


def make_scanned_pdf(text: str = "SCANNED ENGLISH REPORT") -> bytes:
    image = Image.new("RGB", (1200, 900), (250, 248, 240))
    draw = ImageDraw.Draw(image)
    font_path = r"C:\Windows\Fonts\arial.ttf"
    try:
        font = ImageFont.truetype(font_path, 44)
    except OSError:  # pragma: no cover - non-Windows fallback
        font = ImageFont.load_default()
    draw.text((100, 100), text, fill=(20, 20, 20), font=font)
    draw.text((100, 200), "This page is an image processed by OCR.", fill=(20, 20, 20), font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    document = pymupdf.open()
    page = document.new_page(width=400, height=300)
    page.insert_image(page.rect, stream=buffer.getvalue())
    data = document.tobytes()
    document.close()
    return data


def make_scanned_nepali_pdf(font_path: str) -> bytes:
    """Render real Devanagari text, then embed the raster as a scanned page."""
    text = "नेपालको राजधानी काठमाडौं हो"
    source = pymupdf.open()
    source_page = source.new_page(width=560, height=220)
    source_page.insert_font(fontname="Deva", fontfile=font_path)
    source_page.insert_text((50, 110), text, fontname="Deva", fontsize=34)
    try:
        pixmap = source_page.get_pixmap(dpi=300)
    finally:
        source.close()

    document = pymupdf.open()
    page = document.new_page(width=560, height=220)
    page.insert_image(page.rect, stream=pixmap.tobytes("png"))
    data = document.tobytes()
    document.close()
    return data


def test_translation_text_matching_keeps_duplicate_and_wrapped_occurrences():
    spans = [
        ("(b) Who wants to insure", pymupdf.Rect(50, 10, 180, 22)),
        ("(b) Who wants", pymupdf.Rect(50, 30, 130, 42)),
        ("to insure", pymupdf.Rect(50, 42, 95, 54)),
    ]
    boxes = _translation_text_boxes(
        "bwhowantstoinsure",
        spans,
        [],
        pymupdf.Rect(50, 30, 180, 42),
        "left",
    )
    # The exact duplicate and the wrapped occurrence must both remain
    # candidates so the validator can choose by source-position proximity.
    assert len(boxes) >= 2
    assert any(box.y0 == 30 and box.y1 == 54 for box in boxes)


def make_visual_pdf() -> bytes:
    """Digital page with text, a logo image and vector table lines."""
    logo = Image.new("RGB", (80, 80), (220, 230, 250))
    draw = ImageDraw.Draw(logo)
    draw.ellipse((10, 10, 70, 70), fill=(80, 100, 220))
    buffer = io.BytesIO()
    logo.save(buffer, format="PNG")

    document = pymupdf.open()
    page = document.new_page(width=400, height=500)
    page.insert_text((40, 60), "Monthly Financial Report", fontsize=18)
    page.insert_text((40, 100), "Revenue was 1,250,000 NPR.", fontsize=12)
    page.draw_line((40, 120), (360, 120), width=1)
    page.insert_text((40, 150), "Prepared by Ram.", fontsize=12)
    page.insert_image(pymupdf.Rect(300, 30, 370, 100), stream=buffer.getvalue())
    data = document.tobytes()
    document.close()
    return data


@pytest.fixture
def fake_job_environment(tmp_path, monkeypatch):
    settings = replace(
        get_settings(),
        output_dir=str(tmp_path / "jobs"),
        translation_max_input_tokens=24,
        translation_max_new_tokens=64,
        translation_num_beams=1,
    )
    manager = job_service.JobManager(settings=settings)
    monkeypatch.setattr(job_service, "get_job_manager", lambda: manager)
    service = TranslationService(engine=FakeEngine(), settings=settings)
    monkeypatch.setattr(job_service, "get_translation_service", lambda: service)
    return manager, service


def wait_for_job(client, job_id: str, timeout: float = 120.0) -> dict:
    deadline = time.time() + timeout
    status: dict = {}
    while time.time() < deadline:
        response = client.get(f"/api/pdf/jobs/{job_id}")
        assert response.status_code == 200, response.text
        status = response.json()
        if status["status"] in {"completed", "failed"}:
            return status
        time.sleep(0.15)
    raise AssertionError(f"Job did not finish in time: {status}")


def confirm_translation_review(client, status: dict) -> dict:
    if status.get("translation", {}).get("review_status") not in {"available", "required"}:
        return status

    # Review is optional: the machine-generated, structurally validated PDF
    # is already downloadable before any item is accepted.
    assert status["download_available"] is True
    blocked = client.get(f"/api/pdf/jobs/{status['job_id']}/download")
    assert blocked.status_code == 200
    pending = client.post(f"/api/pdf/jobs/{status['job_id']}/review")
    assert pending.status_code == 409
    for item in status["translation"].get("review_items", []):
        response = client.post(
            f"/api/pdf/jobs/{status['job_id']}/review/items/"
            f"{item['element_id']}/accept"
        )
        assert response.status_code == 200, response.text
        status = response.json()
    response = client.post(f"/api/pdf/jobs/{status['job_id']}/review")
    assert response.status_code == 200, response.text
    reviewed = response.json()
    assert reviewed["translation"]["review_status"] == "reviewed"
    return reviewed


def test_analyze_digital_layout(client, multipage_pdf_bytes):
    response = client.post(
        "/api/pdf/analyze",
        files=upload(multipage_pdf_bytes, "three.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["total_pages"] == 3
    assert data["text_elements"] > 0
    assert data["direction"] == "en_to_ne"
    assert [page["page_type"] for page in data["pages"]] == ["digital"] * 3
    first_element = data["pages"][0]["elements"][0]
    assert first_element["id"].startswith("p1-e")
    assert first_element["content"]
    assert len(first_element["bbox"]) == 4
    assert first_element["translation_status"] == "pending"


def test_analyze_rejects_invalid_direction(client, multipage_pdf_bytes):
    response = client.post(
        "/api/pdf/analyze",
        files=upload(multipage_pdf_bytes),
        data={"direction": "fr_to_en"},
    )
    assert response.status_code == 422
    assert "ne_to_en" in response.json()["detail"]


def test_job_uses_verified_text_and_persists_initial_translation_separately(
    client, fake_job_environment, monkeypatch
):
    manager, service = fake_job_environment
    manager.settings = replace(
        manager.settings,
        verification_enabled=True,
        verification_provider="gemini",
        verification_model="gemini-3.8-flash",
        verification_api_key="test-key",
    )
    monkeypatch.setattr(
        service.engine,
        "translate",
        lambda text, _direction: (
            "मासिक वित्तीय प्रतिवेदन"
            if text == "Monthly Financial Report"
            else "राजस्व १,२५०,००० NPR थियो।"
            if "1,250,000" in text
            else "नेपाली अनुवाद"
        ),
    )
    original_bbox = None

    class FakeVerificationService:
        def verify_layout(self, layout, *, release_primary=None):
            nonlocal original_bbox
            element = next(
                item
                for page in layout.pages
                for item in page.elements
                if item.content == "Monthly Financial Report"
            )
            original_bbox = element.bbox
            verified = "मासिक आर्थिक प्रतिवेदन"
            element.translated_text = verified
            element.verification = {
                "status": "corrected",
                "verified_translation": verified,
                "proposed_translation": None,
                "issues": [],
                "confidence": 0.97,
                "correction_reason": "Terminology corrected.",
                "failure_code": None,
            }
            return {
                "status": "corrected",
                "provider": "gemini",
                "model": "gemini-3.8-flash",
                "total": 1,
                "passed": 0,
                "corrected": 1,
                "needs_review": 0,
                "failed": 0,
                "items": [],
                "warnings": [],
            }

    monkeypatch.setattr(
        job_service,
        "get_verification_service",
        lambda: FakeVerificationService(),
    )
    response = client.post(
        "/api/pdf/jobs",
        files=upload(make_visual_pdf(), "verified-report.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 202, response.text

    status = wait_for_job(client, response.json()["job_id"])

    assert status["status"] == "completed", status.get("error") or status
    assert status["translation"]["verification_status"] == "corrected"
    assert status["translation"]["verification_corrected"] == 1
    item = next(
        item
        for item in status["translation"]["review_items"]
        if item["source_text"] == "Monthly Financial Report"
    )
    assert item["initial_translation"] == "मासिक वित्तीय प्रतिवेदन"
    assert item["translated_text"] == "मासिक आर्थिक प्रतिवेदन"
    assert item["machine_translation"] == item["initial_translation"]

    saved_layout = client.get(
        f"/api/pdf/jobs/{status['job_id']}/layout"
    ).json()
    saved_element = next(
        element
        for page in saved_layout["pages"]
        for element in page["elements"]
        if element["content"] == "Monthly Financial Report"
    )
    assert saved_element["initial_translation"] == item["initial_translation"]
    assert saved_element["translated_text"] == item["translated_text"]
    assert saved_element["verification"]["status"] == "corrected"
    assert saved_element["id"] == item["element_id"]
    assert saved_element["page_number"] == item["page_number"]
    assert saved_element["bbox"] == list(original_bbox)


def test_uncertain_verification_does_not_block_download_before_human_review(
    client, fake_job_environment, monkeypatch
):
    manager, service = fake_job_environment
    manager.settings = replace(
        manager.settings,
        verification_enabled=True,
        verification_provider="gemini",
        verification_model="gemini-3.8-flash",
        verification_api_key="test-key",
    )
    monkeypatch.setattr(
        service.engine,
        "translate",
        lambda _text, _direction: "भाडावालाले भाडा तिर्नुपर्छ।",
    )

    class FakeVerificationService:
        def verify_layout(self, layout, *, release_primary=None):
            items = []
            for page in layout.pages:
                for element in page.elements:
                    if element.translation_status != "success":
                        continue
                    result = {
                        "element_id": element.id,
                        "status": "needs_review",
                        "verified_translation": element.initial_translation,
                        "proposed_translation": "किरायेदारले भाडा तिर्नुपर्छ।",
                        "issues": ["Legal language requires human review."],
                        "confidence": None,
                    }
                    element.verification = result
                    items.append(result)
            return {
                "status": "needs_review",
                "provider": "gemini",
                "model": "gemini-3.8-flash",
                "total": len(items),
                "passed": 0,
                "corrected": 0,
                "needs_review": len(items),
                "failed": 0,
                "items": items,
                "warnings": ["Legal language requires human review."],
            }

    monkeypatch.setattr(
        job_service,
        "get_verification_service",
        lambda: FakeVerificationService(),
    )
    response = client.post(
        "/api/pdf/jobs",
        files=upload(make_pdf(["The tenant shall pay rent."]), "lease.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 202, response.text

    status = wait_for_job(client, response.json()["job_id"])

    assert status["status"] == "completed", status.get("error") or status
    assert status["translation"]["verification_review_required"] is True
    assert status["download_available"] is True
    assert status["report"]["output_pdf_generated"] is True
    assert status["report"]["output_pdf_downloadable"] is True
    assert not status["report"]["critical_errors"]
    item = status["translation"]["review_items"][0]
    downloaded_before_review = client.get(
        f"/api/pdf/jobs/{status['job_id']}/download"
    )
    assert downloaded_before_review.status_code == 200

    accepted = client.post(
        f"/api/pdf/jobs/{status['job_id']}/review/items/"
        f"{item['element_id']}/accept"
    )
    assert accepted.status_code == 200, accepted.text
    downloaded = client.get(f"/api/pdf/jobs/{status['job_id']}/download")
    assert downloaded.status_code == 200


def test_job_digital_translation_download_and_layout(
    client, fake_job_environment, monkeypatch
):
    manager, service = fake_job_environment
    monkeypatch.setattr(
        service.engine,
        "translate",
        lambda text, _direction: (
            "नेपाली अनुवाद 1,250,000"
            if "1,250,000" in text
            else "नेपाली अनुवाद"
        ),
    )
    content = make_visual_pdf()

    response = client.post(
        "/api/pdf/jobs",
        files=upload(content, "report.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 202, response.text
    created = response.json()
    assert created["status"] in {"queued", "analyzing"}
    job_id = created["job_id"]
    assert created["download_url"] is None

    status = wait_for_job(client, job_id)
    assert status["status"] == "completed", status
    assert status["progress"] == 100
    assert status["analysis"]["text_elements"] >= 3
    assert status["translation"]["translated"] >= 3
    assert status["reconstruction"]["elements_inserted"] >= 3
    assert "elements_expanded" in status["reconstruction"]
    assert "elements_font_reduced" in status["reconstruction"]
    assert "elements_spacing_adjusted" in status["reconstruction"]
    assert "elements_shifted" in status["reconstruction"]
    assert "elements_truncated" in status["reconstruction"]
    assert "overlaps" in status["reconstruction"]
    assert "validation" in status["reconstruction"], status["reconstruction"]
    assert status["reconstruction"]["validation"]["readable"] is True
    assert (
        status["reconstruction"]["validation"][
            "translated_text_elements_found"
        ]
        >= 3
    )
    assert status["reconstruction"]["validation"]["status"] == "passed"
    assert status["original_text"] and status["translated_text"]
    assert status["translation"]["review_status"] == "available"
    assert status["translation"]["review_items"]
    assert status["translation_status"] == "completed"
    assert status["review_status"] == "available"
    assert status["validation_status"] == "passed"
    assert status["report"]["filename"] == "report.pdf"
    assert status["report"]["page_count"] == 1
    assert (
        status["report"]["extracted_text_elements"]
        == status["analysis"]["text_elements"]
    )
    assert (
        status["report"]["ambiguous_language_elements"]
        == status["analysis"]["ambiguous_language_elements"]
    )
    assert status["report"]["translated_elements"] == status["translation"]["translated"]
    assert status["report"]["output_pdf_generated"] is True
    assert status["report"]["output_pdf_downloadable"] is True
    assert status["report"]["peak_memory_bytes"] is None
    assert status["report"]["peak_memory_status"] == "not_measured"
    assert status["translated_preview_available"] is True
    assert status["download_available"] is True
    assert status["layout_available"] is True
    status_without_text = client.get(
        f"/api/pdf/jobs/{job_id}?include_text=false"
    ).json()
    assert status_without_text["translation"]["review_items"] == []
    status = confirm_translation_review(client, status)
    assert status["download_available"] is True

    download = client.get(status["download_url"])
    assert download.status_code == 200
    assert download.headers["content-type"].startswith("application/pdf")
    assert "attachment" in download.headers["content-disposition"]
    assert "report-translated.pdf" in download.headers["content-disposition"]

    output = pymupdf.open(stream=download.content, filetype="pdf")
    try:
        assert output.page_count == 1
        assert len(output[0].get_image_info()) == 1
        assert len(output[0].get_drawings()) >= 1
        text = " ".join(output[0].get_text("text").split())
        assert "नेपाली अनुवाद" in text
        assert "Monthly Financial Report" not in text
        assert "Revenue was 1,250,000 NPR." not in text
    finally:
        output.close()

    restarted_manager = job_service.JobManager(settings=manager.settings)
    persisted_pdf, persisted_filename = restarted_manager.get_pdf_bytes(job_id)
    assert persisted_pdf == download.content
    assert persisted_filename == "report-translated.pdf"
    monkeypatch.setattr(
        job_service, "get_job_manager", lambda: restarted_manager
    )
    persisted_download = client.get(status["download_url"])
    assert persisted_download.status_code == 200
    assert "report-translated.pdf" in persisted_download.headers["content-disposition"]

    layout = client.get(status["layout_url"])
    assert layout.status_code == 200
    layout_data = layout.json()
    assert layout_data["total_pages"] == 1
    assert layout_data["text_elements"] >= 3
    translated = [
        element
        for page in layout_data["pages"]
        for element in page["elements"]
        if element["translation_status"] == "success"
    ]
    assert translated
    assert all(element["translated_text"] for element in translated)
    assert all(element["content"] for element in translated)

    preview = client.get(
        f"/api/pdf/jobs/{job_id}/preview", params={"page": 1, "source": "translated"}
    )
    assert preview.status_code == 200
    assert preview.headers["content-type"] == "image/png"
    assert preview.content.startswith(b"\x89PNG")

    original_preview = client.get(
        f"/api/pdf/jobs/{job_id}/preview", params={"source": "original"}
    )
    assert original_preview.status_code == 200
    assert original_preview.content.startswith(b"\x89PNG")

    metadata_path = manager._base_dir / job_id / "metadata.json"
    assert metadata_path.is_file()
    persisted_status = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert persisted_status["report"]["filename"] == "report.pdf"
    assert persisted_status["report"]["output_pdf_generated"] is True


def test_job_report_counts_and_preserves_existing_english(client, fake_job_environment):
    response = client.post(
        "/api/pdf/jobs",
        files=upload(make_visual_pdf(), "english-source.pdf"),
        data={"direction": "ne_to_en"},
    )
    assert response.status_code == 202, response.text
    status = wait_for_job(client, response.json()["job_id"])

    report = status["report"]
    assert status["status"] == "completed", status
    assert report["filename"] == "english-source.pdf"
    assert report["page_count"] == 1
    assert report["extracted_text_elements"] == status["analysis"]["text_elements"]
    assert report["english_elements_detected"] >= 3
    assert report["english_elements_preserved"] >= 3
    assert report["nepali_elements_detected"] == 0
    assert report["translated_elements"] == 0
    assert report["skipped_translations"] >= 3
    assert report["failed_translations"] == 0
    assert report["output_pdf_generated"] is True
    assert report["validation_status"] == status["validation_status"]


def test_pdf_validation_warns_when_critical_source_content_is_missing():
    original = pymupdf.open()
    original_page = original.new_page(width=400, height=500)
    original_page.insert_text(
        (40, 60), "Document ID: CDP-2026-014", fontsize=12
    )
    original_page.insert_text(
        (40, 90), "Telephone: +977-01-5550123", fontsize=12
    )
    original_page.insert_text(
        (40, 120), "Budget 1,000,000 NPR and 10%.", fontsize=12
    )
    original_bytes = original.tobytes()
    original.close()

    translated = pymupdf.open()
    translated.new_page(width=400, height=500).insert_text(
        (40, 60), "Translated content", fontsize=12
    )
    translated_bytes = translated.tobytes()
    translated.close()

    layout = SimpleNamespace(
        pages=[
            SimpleNamespace(
                page_number=1,
                elements=[
                    SimpleNamespace(
                        id="p1-e1",
                        content=(
                            "Document ID: CDP-2026-014; "
                            "Telephone: +977-01-5550123; "
                            "Budget 1,000,000 NPR and 10%."
                        ),
                        translated_text="Translated content",
                        translation_status="success",
                        bbox=(35, 40, 260, 70),
                    )
                ],
            )
        ]
    )

    validation, warnings = job_service._validate_reconstructed_pdf(
        original_bytes,
        translated_bytes,
        layout,
        require_translated_text=True,
    )

    assert validation["readable"] is True
    assert validation["status"] == "critical"
    assert validation["translated_text_elements_found"] == 1
    assert validation["bbox_elements_measured"] == 1
    assert validation["bbox_comparisons"][0]["element_id"] == "p1-e1"
    assert validation["bbox_comparisons"][0]["original_bbox"] == (
        35.0,
        40.0,
        260.0,
        70.0,
    )
    assert validation["critical_values_missing"] >= 2
    assert validation["numeric_mismatch_pages"] == 1
    assert any("phone" in warning for warning in warnings)
    assert any("numeric values differ" in warning for warning in warnings)

    empty_output = pymupdf.open()
    empty_output.new_page(width=400, height=500)
    empty_output_bytes = empty_output.tobytes()
    empty_output.close()
    empty_validation, empty_warnings = job_service._validate_reconstructed_pdf(
        original_bytes,
        empty_output_bytes,
        layout,
        require_translated_text=True,
    )
    assert empty_validation["status"] == "critical"
    assert empty_validation["translated_text_elements_missing"] == 1
    assert any("no translated text" in warning for warning in empty_warnings)

    with pytest.raises(
        job_service.reconstruction_service.ReconstructionOpenError,
        match="could not be reopened",
    ):
        job_service._validate_reconstructed_pdf(
            original_bytes,
            b"not a PDF",
            layout,
            require_translated_text=True,
        )


def test_numeric_value_counts_recognizes_devanagari_digits_before_labels():
    assert job_service._numeric_value_counts(
        "१क) २ख) 2024A Policy 004-1204"
    ) == {"1": 1, "2": 1, "004": 1, "1204": 1}


def _nepali_to_english_layout(source: str, translated: str):
    return SimpleNamespace(
        direction="ne_to_en",
        pages=[
            SimpleNamespace(
                page_number=1,
                elements=[
                    SimpleNamespace(
                        id="p1-e1",
                        content=source,
                        translated_text=translated,
                        translation_status="success",
                        source="digital",
                        bbox=(40, 40, 400, 90),
                    )
                ],
            )
        ],
    )


def test_validation_rejects_nepali_output_for_a_ne_to_en_job(
    nepali_pdf_bytes, devanagari_font
):
    source = "नमस्ते संसार। यो एक परीक्षण हो।"
    translated_bytes = make_pdf([source], devanagari_font)
    layout = _nepali_to_english_layout(source, source)

    validation, warnings = job_service._validate_reconstructed_pdf(
        nepali_pdf_bytes,
        translated_bytes,
        layout,
        require_translated_text=True,
    )

    assert validation["status"] == "critical"
    assert validation["unchanged_translations"] == 1
    assert validation["target_english_chars"] == 0
    assert any(issue["code"] == "translation_unchanged" for issue in validation["issues"])
    assert any("no English text" in warning for warning in warnings)


def test_validation_detects_original_nepali_left_in_output(
    nepali_pdf_bytes, devanagari_font
):
    source = "नमस्ते संसार। यो एक परीक्षण हो।"
    translated = "Hello world. This is a test."
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_font(fontname="Deva", fontfile=devanagari_font)
    page.insert_text((60, 80), source, fontname="Deva", fontsize=12)
    page.insert_text((60, 120), translated, fontname="helv", fontsize=12)
    translated_bytes = document.tobytes()
    document.close()
    layout = _nepali_to_english_layout(source, translated)

    validation, warnings = job_service._validate_reconstructed_pdf(
        nepali_pdf_bytes,
        translated_bytes,
        layout,
        require_translated_text=True,
    )

    assert validation["status"] == "critical"
    assert validation["original_text_remaining"] == 1
    assert any(issue["code"] == "original_text_remaining" for issue in validation["issues"])
    assert any("still present" in warning for warning in warnings)


def test_validation_blocks_final_text_box_overlaps():
    source_one = "नमस्ते संसार।"
    source_two = "काठमाडौं नेपालको राजधानी हो।"
    original_bytes = make_pdf(["Original form."])
    output = pymupdf.open()
    page = output.new_page(width=595, height=842)
    page.insert_text((60, 100), "Hello world.", fontsize=12)
    page.insert_text((60, 100), "Good morning.", fontsize=12)
    translated_bytes = output.tobytes()
    output.close()
    layout = SimpleNamespace(
        direction="ne_to_en",
        pages=[
            SimpleNamespace(
                page_number=1,
                elements=[
                    SimpleNamespace(
                        id="p1-e1",
                        content=source_one,
                        translated_text="Hello world.",
                        translation_status="success",
                        source="digital",
                        bbox=(50, 80, 200, 105),
                    ),
                    SimpleNamespace(
                        id="p1-e2",
                        content=source_two,
                        translated_text="Good morning.",
                        translation_status="success",
                        source="digital",
                        bbox=(50, 80, 200, 105),
                    ),
                ],
            )
        ],
    )

    validation, warnings = job_service._validate_reconstructed_pdf(
        original_bytes,
        translated_bytes,
        layout,
        require_translated_text=True,
    )

    assert validation["status"] == "critical"
    assert validation["overlap_count"] == 1
    assert any(issue["code"] == "final_text_overlap" for issue in validation["issues"])
    assert any("overlap by" in warning for warning in warnings)


def test_validation_blocks_text_outside_page_bounds():
    source = "नमस्ते संसार।"
    original_bytes = make_pdf([source])
    output = pymupdf.open()
    page = output.new_page(width=400, height=500)
    page.insert_text((60, 500), "Hello world.", fontsize=20)
    translated_bytes = output.tobytes()
    output.close()
    layout = _nepali_to_english_layout(source, "Hello world.")

    validation, _warnings = job_service._validate_reconstructed_pdf(
        original_bytes,
        translated_bytes,
        layout,
        require_translated_text=True,
    )

    assert validation["status"] == "critical"
    assert any(
        issue["code"] == "text_out_of_page" for issue in validation["issues"]
    )


def test_validation_requires_unique_occurrences_for_repeated_short_text():
    original_bytes = make_pdf(["Original form."])
    output = pymupdf.open()
    page = output.new_page(width=400, height=500)
    page.insert_text((60, 100), "The", fontsize=12)
    page.insert_text((60, 120), "The", fontsize=12)
    page.insert_text((60, 140), "The insurance policy", fontsize=12)
    translated_bytes = output.tobytes()
    output.close()
    layout = SimpleNamespace(
        direction="ne_to_en",
        pages=[
            SimpleNamespace(
                page_number=1,
                elements=[
                    SimpleNamespace(
                        id=f"p1-e{index}",
                        content=source,
                        translated_text="The",
                        translation_status="success",
                        source="digital",
                        bbox=(50, 80 + index * 20, 150, 100 + index * 20),
                    )
                    for index, source in enumerate(
                        ("नमस्ते संसार।", "काठमाडौं नेपाल।", "पोखरा नेपाल।"),
                        start=1,
                    )
                ],
            )
        ],
    )

    validation, _warnings = job_service._validate_reconstructed_pdf(
        original_bytes,
        translated_bytes,
        layout,
        require_translated_text=True,
    )

    assert validation["status"] == "critical"
    assert validation["translated_text_elements_expected"] == 3
    assert validation["translated_text_elements_found"] == 2
    assert validation["translated_text_elements_missing"] == 1
    assert any(
        issue["code"] == "missing_translated_text"
        for issue in validation["issues"]
    )


def test_validation_accepts_english_only_ne_to_en_output(nepali_pdf_bytes):
    source = "नमस्ते संसार। यो एक परीक्षण हो।"
    translated = "Hello world. This is a test."
    translated_bytes = make_pdf([translated])
    layout = _nepali_to_english_layout(source, translated)

    validation, warnings = job_service._validate_reconstructed_pdf(
        nepali_pdf_bytes,
        translated_bytes,
        layout,
        require_translated_text=True,
    )

    assert validation["status"] == "passed", validation["issues"]
    assert validation["translation_not_applied"] == 0
    assert validation["original_text_remaining"] == 0
    assert validation["target_english_chars"] > 0
    assert not any("no English text" in warning for warning in warnings)


def test_reconstruction_warnings_are_counted_and_classified_by_page():
    validation = {
        "issues": [],
        "pages": [{"page_number": 1, "text_overflow_elements": 0}],
    }
    result = SimpleNamespace(
        metadata={
            "elements_font_reduced": 1,
            "elements_expanded": 1,
            "elements_truncated": 1,
            "overlaps": 1,
        },
        pages=[
            SimpleNamespace(
                page_number=1,
                elements_font_reduced=1,
                elements_expanded=1,
                elements_truncated=1,
                overlaps=1,
            )
        ],
        warnings=[
            "Page 1, Element p1-e1: [clipping] text reaches the page edge.",
            "Page 1, Element p1-e1: [significant-shrink] font reduced.",
            "Page 1, Element p1-e2: [overlap] text boxes overlap.",
        ],
    )

    job_service._merge_reconstruction_metrics(validation, result)

    assert validation["text_overflow_elements"] == 1
    assert validation["pages"][0]["text_overflow_elements"] == 1
    assert validation["pages"][0]["font_size_reductions"] == 1
    assert validation["pages"][0]["elements_expanded"] == 1
    assert validation["pages"][0]["elements_truncated"] == 1
    assert validation["pages"][0]["overlap_count"] == 1
    assert validation["issue_counts"] == {
        "critical": 2,
        "warning": 1,
        "informational": 0,
    }
    assert validation["status"] == "critical"


def test_critical_reconstruction_warnings_survive_noncritical_issue_cap():
    validation = {"issues": [], "pages": []}
    result = SimpleNamespace(
        metadata={},
        pages=[],
        warnings=[
            *(
                "[layout-expanded] Informational layout adjustment."
                for _ in range(job_service._MAX_WARNINGS)
            ),
            "Page 1, Element p1-e1: [unresolved] Text could not be placed.",
        ],
    )

    job_service._merge_reconstruction_metrics(validation, result)

    assert validation["status"] == "critical"
    assert len(validation["issues"]) == job_service._MAX_WARNINGS + 1
    assert validation["issues"][-1]["code"] == "unresolved"


def test_translation_correction_persists_and_is_used_in_rebuilt_pdf(
    client, fake_job_environment, monkeypatch
):
    manager, service = fake_job_environment
    monkeypatch.setattr(
        service.engine,
        "translate",
        lambda text, _direction: (
            "Financial report"
            if "Monthly" in text
            else "Revenue 1,250,000"
            if "Revenue" in text
            else "Prepared by Ram"
        ),
    )
    response = client.post(
        "/api/pdf/jobs",
        files=upload(make_visual_pdf(), "review-correction.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 202, response.text
    status = wait_for_job(client, response.json()["job_id"])
    assert status["status"] == "completed"
    item = status["translation"]["review_items"][0]
    assert item["review_status"] == "pending"
    original_layout = client.get(status["layout_url"]).json()
    original_element = next(
        element
        for page in original_layout["pages"]
        for element in page["elements"]
        if element["id"] == item["element_id"]
    )
    original_bbox = original_element["bbox"]

    restarted_manager = job_service.JobManager(settings=manager.settings)
    monkeypatch.setattr(
        job_service, "get_job_manager", lambda: restarted_manager
    )
    correction = "Human corrected report"
    empty_correction = client.put(
        f"/api/pdf/jobs/{status['job_id']}/review/items/{item['element_id']}",
        json={"translated_text": "   "},
    )
    assert empty_correction.status_code == 422
    response = client.put(
        f"/api/pdf/jobs/{status['job_id']}/review/items/{item['element_id']}",
        json={"translated_text": correction},
    )
    assert response.status_code == 200, response.text
    corrected = response.json()
    corrected_item = next(
        row
        for row in corrected["translation"]["review_items"]
        if row["element_id"] == item["element_id"]
    )
    assert corrected_item["source_text"] == item["source_text"]
    assert corrected_item["machine_translation"] == item["translated_text"]
    assert corrected_item["translated_text"] == correction
    assert corrected_item["review_status"] == "corrected"
    assert corrected_item["bbox"] == original_bbox
    assert corrected["download_available"] is True
    assert corrected["translated_preview_available"] is True

    persisted_layout = client.get(
        f"/api/pdf/jobs/{status['job_id']}/layout"
    ).json()
    persisted_element = next(
        element
        for page in persisted_layout["pages"]
        for element in page["elements"]
        if element["id"] == item["element_id"]
    )
    assert persisted_element["content"] == item["source_text"]
    assert persisted_element["translated_text"] == correction
    assert persisted_element["bbox"] == original_bbox
    assert correction in corrected["translated_text"]

    reviewed = confirm_translation_review(client, corrected)
    assert reviewed["download_available"] is True
    assert all(
        row["review_status"] in {"accepted", "corrected"}
        for row in reviewed["translation"]["review_items"]
    )
    download = client.get(
        f"/api/pdf/jobs/{status['job_id']}/download"
    )
    assert download.status_code == 200
    output = pymupdf.open(stream=download.content, filetype="pdf")
    try:
        output_text = " ".join(output[0].get_text("text").split())
        assert correction in output_text
        assert "Financial report" not in output_text
    finally:
        output.close()


def test_job_critical_validation_keeps_generated_pdf_downloadable(
    client, fake_job_environment, monkeypatch
):
    _manager, service = fake_job_environment
    monkeypatch.setattr(
        service.engine,
        "translate",
        lambda text, _direction: "????? ??????? ????????? ?,???,???" if "1,250,000" in text else "????? ??????? ?????????",
    )

    response = client.post(
        "/api/pdf/jobs",
        files=upload(make_visual_pdf(), "missing-number.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 202, response.text
    status = wait_for_job(client, response.json()["job_id"])

    assert status["status"] == "completed", status.get("error") or status
    assert status["download_available"] is True
    assert status["reconstruction"]["validation"]["status"] == "critical"
    assert (
        status["reconstruction"]["validation"]["numeric_mismatch_pages"] == 1
    )
    assert status["report"]["critical_errors"]
    assert status["report"]["output_pdf_generated"] is True
    assert status["report"]["output_pdf_downloadable"] is True
    assert any("numeric values differ" in warning for warning in status["warnings"])
    download = client.get(f"/api/pdf/jobs/{status['job_id']}/download")
    assert download.status_code == 200
    assert download.headers["content-type"].startswith("application/pdf")
    output = pymupdf.open(stream=download.content, filetype="pdf")
    try:
        assert output.page_count == 1
        assert output[0].get_text("text").strip()
    finally:
        output.close()


def test_job_scanned_page_uses_ocr_and_preserves_image(
    client, fake_job_environment
):
    try:
        languages = ocr_service.available_languages()
    except ocr_service.OCRError as exc:
        pytest.skip(f"Tesseract OCR unavailable: {exc}")
    if "eng" not in languages:  # pragma: no cover - environment specific
        pytest.skip("Tesseract English language data is unavailable.")

    response = client.post(
        "/api/pdf/jobs",
        files=upload(make_scanned_pdf(), "scan.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    status = wait_for_job(client, job_id)

    assert status["status"] == "completed", status
    assert status["analysis"]["scanned_pages"] == 1
    assert status["analysis"]["ocr_pages"] == 1
    assert status["analysis"]["mean_ocr_confidence"] is not None
    page = status["pages"][0]
    assert page["source"] == "ocr"
    assert page["ocr_used"] is True
    assert page["element_count"] > 0
    assert "SCANNED" in page["original_text"].upper()
    assert any("Raster (OCR)" in warning for warning in status["warnings"])

    status = confirm_translation_review(client, status)
    download = client.get(status["download_url"])
    assert download.status_code == 200
    output = pymupdf.open(stream=download.content, filetype="pdf")
    try:
        assert output.page_count == 1
        assert len(output[0].get_image_info()) == 1
    finally:
        output.close()


def test_job_digital_nepali_preserves_original_and_reconstructs(
    client, fake_job_environment, nepali_pdf_bytes
):
    response = client.post(
        "/api/pdf/jobs",
        files=upload(nepali_pdf_bytes, "nepali.pdf"),
        data={"direction": "ne_to_en"},
    )
    assert response.status_code == 202, response.text
    status = wait_for_job(client, response.json()["job_id"])

    assert status["status"] == "completed", status
    assert status["pages"][0]["source"] == "digital"
    assert "नमस्ते" in status["original_text"]
    assert "नमस्ते" in status["pages"][0]["original_text"]
    assert status["translation"]["translated"] >= 1
    assert status["report"]["nepali_elements_detected"] >= 1
    assert status["report"]["translated_elements"] >= 1
    assert status["report"]["output_pdf_generated"] is True
    status = confirm_translation_review(client, status)

    layout = client.get(status["layout_url"]).json()
    first = layout["pages"][0]["elements"][0]
    assert "नमस्ते" in first["content"]
    assert first["translated_text"]
    assert first["translation_status"] == "success"

    download = client.get(status["download_url"])
    assert download.status_code == 200
    output = pymupdf.open(stream=download.content, filetype="pdf")
    try:
        assert output.page_count == 1
        assert output[0].get_text("text").strip()
    finally:
        output.close()


def test_job_scanned_nepali_uses_ocr_with_devanagari_text(
    client, fake_job_environment, devanagari_font
):
    if not devanagari_font:
        pytest.skip("No Devanagari font available for the Nepali OCR test.")
    try:
        languages = ocr_service.available_languages()
    except ocr_service.OCRError as exc:
        pytest.skip(f"Tesseract OCR unavailable: {exc}")
    if "nep" not in languages:  # pragma: no cover - environment specific
        pytest.skip("Tesseract Nepali language data is unavailable.")

    response = client.post(
        "/api/pdf/jobs",
        files=upload(make_scanned_nepali_pdf(devanagari_font), "ne-scan.pdf"),
        data={"direction": "ne_to_en"},
    )
    assert response.status_code == 202, response.text
    status = wait_for_job(client, response.json()["job_id"])

    assert status["status"] == "completed", status
    assert status["analysis"]["scanned_pages"] == 1
    assert status["analysis"]["ocr_pages"] == 1
    assert status["analysis"]["mean_ocr_confidence"] is not None
    page = status["pages"][0]
    assert page["source"] == "ocr"
    assert page["ocr_used"] is True
    assert any("\u0900" <= char <= "\u097f" for char in page["original_text"])
    assert any("\u0900" <= char <= "\u097f" for char in status["original_text"])
    assert status["translated_text"]
    assert status["report"]["ocr_generated_elements"] == page["element_count"]
    assert status["report"]["nepali_elements_detected"] >= 1

    status = confirm_translation_review(client, status)
    download = client.get(status["download_url"])
    assert download.status_code == 200
    output = pymupdf.open(stream=download.content, filetype="pdf")
    try:
        assert output.page_count == 1
        assert len(output[0].get_image_info()) == 1
    finally:
        output.close()


def test_job_translation_failure_preserves_original_and_layout(
    client, tmp_path, monkeypatch, multipage_pdf_bytes
):
    settings = replace(
        get_settings(),
        output_dir=str(tmp_path / "jobs"),
        translation_max_input_tokens=24,
        translation_max_new_tokens=64,
        translation_num_beams=1,
    )
    manager = job_service.JobManager(settings=settings)
    service = TranslationService(
        engine=FakeEngine(load_error="fake model is unavailable"),
        settings=settings,
    )
    monkeypatch.setattr(job_service, "get_job_manager", lambda: manager)
    monkeypatch.setattr(job_service, "get_translation_service", lambda: service)

    response = client.post(
        "/api/pdf/jobs",
        files=upload(multipage_pdf_bytes, "three.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    status = wait_for_job(client, job_id)

    assert status["status"] == "failed"
    assert status["download_available"] is False
    assert status["layout_available"] is True
    assert "Page one" in status["original_text"]
    assert status["error"] and "fake model" in status["error"]
    assert status["report"]["failed_translations"] > 0
    assert status["report"]["output_pdf_generated"] is False

    layout = client.get(status["layout_url"])
    assert layout.status_code == 200
    assert "Page one" in layout.json()["pages"][0]["elements"][0]["content"]

    download = client.get(f"/api/pdf/jobs/{job_id}/download")
    assert download.status_code == 409


def test_job_rejects_invalid_pdf(client, fake_job_environment, corrupt_pdf_bytes):
    response = client.post(
        "/api/pdf/jobs",
        files=upload(corrupt_pdf_bytes, "broken.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 400


def test_job_rejects_encrypted_pdf(client, fake_job_environment, encrypted_pdf_bytes):
    response = client.post(
        "/api/pdf/jobs",
        files=upload(encrypted_pdf_bytes, "locked.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 422
    assert "password" in response.json()["detail"].lower()


def make_signature_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=400, height=300)
    page.insert_text(
        (40, 60),
        "Nepal government office document for review.",
        fontsize=11,
    )
    page.insert_text((40, 120), "Signature:", fontsize=11)
    for offset in (0, 4, 8):
        page.draw_line(
            (110, 115 + offset),
            (240, 108 + offset),
            color=(0, 0, 0),
            width=2.2,
        )
    stamp = Image.new("RGB", (80, 80), (245, 235, 210))
    stamp_draw = ImageDraw.Draw(stamp)
    stamp_draw.ellipse((6, 6, 74, 74), outline=(150, 35, 35), width=4)
    stamp_buffer = io.BytesIO()
    stamp.save(stamp_buffer, format="PNG")
    page.insert_text((285, 165), "OFFICIAL STAMP", fontsize=8)
    page.insert_image(
        pymupdf.Rect(300, 175, 370, 245),
        stream=stamp_buffer.getvalue(),
    )
    data = document.tobytes()
    document.close()
    return data


def test_job_replaces_detected_signature_with_literal(
    client, fake_job_environment
):
    response = client.post(
        "/api/pdf/jobs",
        files=upload(make_signature_pdf(), "signature.pdf"),
        data={"direction": "ne_to_en"},
    )
    assert response.status_code == 202, response.text
    status = wait_for_job(client, response.json()["job_id"])

    assert status["status"] == "completed", status
    assert status["analysis"]["signature_candidates"] >= 1
    assert status["reconstruction"]["signatures_replaced"] >= 1
    assert status["report"]["signature_replacements"] >= 1
    assert status["report"]["uncertain_signature_detections"] == 0

    layout = client.get(status["layout_url"]).json()
    regions = layout["pages"][0]["signature_regions"]
    assert regions
    assert regions[0]["replacement"] == "[signature]"
    assert regions[0]["status"] != "uncertain"

    download = client.get(status["download_url"])
    assert download.status_code == 200
    output = pymupdf.open(stream=download.content, filetype="pdf")
    try:
        text = output[0].get_text("text")
        assert "Signature:" in text
        assert "OFFICIAL STAMP" in text
        assert "[signature]" in text
        assert len(output[0].get_image_info()) == 1
        residual_ink = [
            pymupdf.Rect(drawing["rect"])
            for drawing in output[0].get_drawings()
            if pymupdf.Rect(drawing["rect"]).height <= 8
            and pymupdf.Rect(drawing["rect"]).width >= 20
        ]
        assert residual_ink == []
    finally:
        output.close()
    assert not any("could not be located" in warning for warning in status["warnings"])
    validation = status["reconstruction"]["validation"]
    assert not any(
        issue["code"] == "vector_drawings_missing" for issue in validation["issues"]
    )


def test_ambiguous_devanagari_is_preserved_without_critical_validation(
    client, fake_job_environment, devanagari_font
):
    if not devanagari_font:
        pytest.skip("No Devanagari font available for the ambiguity test.")

    document = pymupdf.open()
    page = document.new_page(width=400, height=300)
    page.insert_font(fontname="Deva", fontfile=devanagari_font)
    page.insert_text(
        (40, 70), "नगरपालिका कार्यालय", fontname="Deva", fontsize=12
    )
    page.insert_text((40, 115), "कखगघचछ", fontname="Deva", fontsize=12)
    data = document.tobytes()
    document.close()

    response = client.post(
        "/api/pdf/jobs",
        files=upload(data, "ambiguous.pdf"),
        data={"direction": "ne_to_en"},
    )
    assert response.status_code == 202, response.text
    status = wait_for_job(client, response.json()["job_id"])

    assert status["status"] == "completed", status
    assert status["analysis"]["ambiguous_language_elements"] >= 1
    validation = status["reconstruction"]["validation"]
    assert validation["ambiguous_language_preserved"] >= 1
    assert validation["status"] != "critical", validation["issues"]
    assert status["download_available"] is True

    layout = client.get(status["layout_url"]).json()
    ambiguous = [
        element
        for layout_page in layout["pages"]
        for element in layout_page["elements"]
        if element["detected_language"] == "ambiguous"
    ]
    assert ambiguous
    assert ambiguous[0]["translated_text"] == ambiguous[0]["content"]


def test_job_multipage_preserves_page_count_dimensions_and_text(
    client, fake_job_environment, multipage_pdf_bytes
):
    original = pymupdf.open(stream=multipage_pdf_bytes, filetype="pdf")
    try:
        original_sizes = [
            (round(page.rect.width, 2), round(page.rect.height, 2))
            for page in original
        ]
    finally:
        original.close()

    response = client.post(
        "/api/pdf/jobs",
        files=upload(multipage_pdf_bytes, "three.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 202, response.text
    status = wait_for_job(client, response.json()["job_id"])
    assert status["status"] == "completed", status
    assert status["total_pages"] == 3
    assert len(status["pages"]) == 3

    status = confirm_translation_review(client, status)
    download = client.get(status["download_url"])
    assert download.status_code == 200
    output = pymupdf.open(stream=download.content, filetype="pdf")
    try:
        assert output.page_count == 3
        for index, page in enumerate(output):
            assert (round(page.rect.width, 2), round(page.rect.height, 2)) == (
                original_sizes[index]
            )
            # No page may become blank; every page keeps translated text.
            text = page.get_text()
            assert "[en_to_ne]" in text
    finally:
        output.close()


def test_job_reports_ocr_failure_and_keeps_layout(
    client, fake_job_environment, monkeypatch
):
    def fail_ocr(*args, **kwargs):
        raise ocr_service.OCRError("simulated Tesseract failure")

    monkeypatch.setattr(ocr_service, "ocr_page", fail_ocr)

    response = client.post(
        "/api/pdf/jobs",
        files=upload(make_scanned_pdf(), "scan.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    status = wait_for_job(client, job_id)

    assert status["status"] == "failed"
    assert status["layout_available"] is True
    assert status["download_available"] is False
    combined = " ".join(status["warnings"] + [status["error"] or ""]).lower()
    assert "ocr" in combined and "failed" in combined

    layout = client.get(status["layout_url"])
    assert layout.status_code == 200
    assert layout.json()["pages"][0]["source"] == "none"
    assert layout.json()["pages"][0]["elements"] == []


def test_job_blank_pdf_fails_clearly_with_layout(
    client, fake_job_environment, blank_pdf_bytes
):
    response = client.post(
        "/api/pdf/jobs",
        files=upload(blank_pdf_bytes, "blank.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 202, response.text
    status = wait_for_job(client, response.json()["job_id"])

    assert status["status"] == "failed"
    assert status["layout_available"] is True
    assert status["download_available"] is False
    assert "No translatable text" in (status["error"] or "")
    assert status["analysis"]["empty_pages"] == 1


def test_job_with_failed_elements_never_generates_download(
    client, fake_job_environment
):
    _manager, service = fake_job_environment
    service.engine.fail_contains = "Revenue"
    response = client.post(
        "/api/pdf/jobs",
        files=upload(make_visual_pdf(), "partial-failure.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    status = wait_for_job(client, job_id)

    assert status["status"] == "failed"
    assert status["translation"]["failed"] > 0
    assert status["download_available"] is False
    assert status["translated_preview_available"] is False
    assert "No translated PDF was generated" in status["error"]
    assert client.get(f"/api/pdf/jobs/{job_id}/download").status_code == 409


def test_job_unknown_id_returns_404(client, fake_job_environment):
    response = client.get("/api/pdf/jobs/" + "a" * 32)
    assert response.status_code == 404


def test_job_download_before_completion_returns_409(client, fake_job_environment):
    manager, _ = fake_job_environment
    # A metadata-only job directory simulates a queued job restored from disk.
    job_id = "b" * 32
    job_dir = manager._base_dir / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "original.pdf").write_bytes(make_visual_pdf())
    response = client.get(f"/api/pdf/jobs/{job_id}/download")
    assert response.status_code == 409
