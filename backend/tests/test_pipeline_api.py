"""API-level tests for layout analysis and background translation jobs."""

from __future__ import annotations

import io
import time
from dataclasses import replace
from types import SimpleNamespace

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.config import get_settings
from app.services import job_service, ocr_service
from app.services.translation_service import TranslationService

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
    assert status["download_available"] is True
    assert status["layout_available"] is True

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

    metadata_exists = any((manager._base_dir / job_id).glob("metadata.json"))
    assert metadata_exists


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
        "critical": 1,
        "warning": 2,
        "informational": 0,
    }
    assert validation["status"] == "critical"


def test_job_critical_validation_errors_prevent_pdf_download(
    client, fake_job_environment, monkeypatch
):
    _manager, service = fake_job_environment
    monkeypatch.setattr(
        service.engine,
        "translate",
        lambda _text, _direction: "नेपाली अनुवाद",
    )

    response = client.post(
        "/api/pdf/jobs",
        files=upload(make_visual_pdf(), "missing-number.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 202, response.text
    status = wait_for_job(client, response.json()["job_id"])

    assert status["status"] == "failed"
    assert status["download_available"] is False
    assert status["reconstruction"]["validation"]["status"] == "critical"
    assert (
        status["reconstruction"]["validation"]["numeric_mismatch_pages"] == 1
    )
    assert any("numeric values differ" in warning for warning in status["warnings"])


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
    assert status["download_available"] is True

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
            assert "[en_to_ne]" in page.get_text("text")
    finally:
        output.close()


def make_stamped_pdf() -> bytes:
    """Digital report with a logo, a stamp image, and a vector signature."""
    logo = Image.new("RGB", (120, 60), (235, 240, 250))
    logo_draw = ImageDraw.Draw(logo)
    logo_draw.rectangle((4, 4, 116, 56), outline=(20, 60, 160), width=3)
    logo_draw.text((18, 18), "LOGO", fill=(20, 60, 160))

    stamp = Image.new("RGBA", (120, 120), (255, 255, 255, 0))
    stamp_draw = ImageDraw.Draw(stamp)
    stamp_draw.ellipse((5, 5, 115, 115), outline=(200, 20, 20), width=6)
    stamp_draw.text((34, 52), "PAID", fill=(200, 20, 20))

    logo_buffer = io.BytesIO()
    logo.save(logo_buffer, format="PNG")
    stamp_buffer = io.BytesIO()
    stamp.save(stamp_buffer, format="PNG")

    document = pymupdf.open()
    page = document.new_page(width=420, height=560)
    page.insert_text((42, 60), "Quarterly statement", fontsize=18)
    page.insert_text((42, 100), "Balance due is 25,000 NPR.", fontsize=12)
    page.insert_image(pymupdf.Rect(42, 120, 162, 180), stream=logo_buffer.getvalue())
    page.insert_image(
        pymupdf.Rect(280, 400, 400, 520),
        stream=stamp_buffer.getvalue(),
        overlay=True,
    )
    # Signature-like vector path.
    page.draw_bezier((60, 430), (90, 390), (130, 480), (170, 430), width=1.5)
    page.draw_line((60, 445), (170, 445), width=0.8)
    data = document.tobytes()
    document.close()
    return data


def test_job_preserves_logo_stamp_signature_and_vector_graphics(
    client, fake_job_environment
):
    content = make_stamped_pdf()
    original = pymupdf.open(stream=content, filetype="pdf")
    try:
        original_images = len(original[0].get_image_info())
        original_drawings = len(original[0].get_drawings())
    finally:
        original.close()
    assert original_images == 2
    assert original_drawings >= 2

    response = client.post(
        "/api/pdf/jobs",
        files=upload(content, "stamped.pdf"),
        data={"direction": "en_to_ne"},
    )
    assert response.status_code == 202, response.text
    status = wait_for_job(client, response.json()["job_id"])
    assert status["status"] == "completed", status
    assert status["reconstruction"]["images_before"] == original_images
    assert status["reconstruction"]["images_after"] == original_images
    assert status["reconstruction"]["drawings_after"] >= original_drawings

    download = client.get(status["download_url"])
    assert download.status_code == 200
    output = pymupdf.open(stream=download.content, filetype="pdf")
    try:
        page = output[0]
        assert len(page.get_image_info()) == original_images
        assert len(page.get_drawings()) >= original_drawings
        text = page.get_text("text")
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
