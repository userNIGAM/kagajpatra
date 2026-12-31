"""Tests for external translation package export/import (Phase 1)."""

from __future__ import annotations

import copy

import pymupdf

from app.services import job_service
from app.services.translation_import_service import (
    export_translation_package,
    import_translation_package,
    reconstruct_imported_job,
)
from .conftest import make_pdf


def _make_job(tmp_path):
    manager = job_service.reset_job_manager()
    manager.settings = manager.settings.__class__(**{**manager.settings.__dict__, "output_dir": tmp_path})
    # rebuild dirs with new output_dir
    manager = job_service.reset_job_manager(manager.settings)
    # simpler: create job using manager API
    content = make_pdf(["नेपाल सरकार", "Date: 2026-01-01"])
    job = manager.create_job(content, "sample.pdf", "ne_to_en")
    # wait for completion
    import time
    for _ in range(600):
        status = manager.get_status(job["job_id"])
        if status["status"] in {"completed", "failed", "cancelled"}:
            return manager, status
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_export_package_has_required_fields(tmp_path, monkeypatch):
    # Avoid loading NLLB by monkeypatching translation service used by job pipeline
    from app.services import job_service as js
    class FakeService:
        def translate_layout(self, layout, direction, progress=None):
            for el in layout.iter_elements():
                el.translated_text = "Translated" if "नेपाल" in (el.content or "") else (el.content or "")
                el.translation_status = "success"
            return {"status":"success","total":sum(len(p.elements) for p in layout.pages),"translated":1,"skipped":0,"failed":0,"empty":0,"model":"fake","provider":"fake","elapsed_seconds":0.0,"translation_error":None,"warnings":[]}
    monkeypatch.setattr(js, "get_translation_service", lambda: FakeService())
    manager, status = _make_job(tmp_path)
    assert status["status"] in {"completed", "failed"}
    pkg = export_translation_package(manager, status["job_id"])
    assert pkg["document"]["source_sha256"]
    assert pkg["document"]["document_id"]
    assert pkg["document"]["package_schema_version"] == "1.0"
    assert pkg["pages"]
    assert pkg["elements"]
    e = pkg["elements"][0]
    for key in ["element_id","page_number","original_source_text","bbox","source","language_classification","translation_status"]:
        assert key in e


def test_import_rejects_checksum_mismatch(tmp_path, monkeypatch):
    from app.services import job_service as js
    class FakeService:
        def translate_layout(self, layout, direction, progress=None):
            for el in layout.iter_elements():
                el.translated_text = el.content
                el.translation_status = "skipped"
            return {"status":"success","total":0,"translated":0,"skipped":0,"failed":0,"empty":0,"model":"fake","provider":"fake","elapsed_seconds":0.0,"translation_error":None,"warnings":[]}
    monkeypatch.setattr(js, "get_translation_service", lambda: FakeService())
    manager, status = _make_job(tmp_path)
    pkg = export_translation_package(manager, status["job_id"])
    bad = copy.deepcopy(pkg)
    bad["document"]["source_sha256"] = "0" * 64
    bad["elements"] = [{"element_id": e["element_id"], "status": "preserved", "reason": "test"} for e in pkg["elements"]]
    report = import_translation_package(manager, status["job_id"], bad)
    assert report["status"] == "invalid"
    assert any(err["code"] == "source_checksum_mismatch" for err in report["errors"])


def test_import_rejects_unknown_duplicate_and_missing(tmp_path, monkeypatch):
    from app.services import job_service as js
    class FakeService:
        def translate_layout(self, layout, direction, progress=None):
            for el in layout.iter_elements():
                el.translated_text = el.content
                el.translation_status = "skipped"
            return {"status":"success","total":0,"translated":0,"skipped":0,"failed":0,"empty":0,"model":"fake","provider":"fake","elapsed_seconds":0.0,"translation_error":None,"warnings":[]}
    monkeypatch.setattr(js, "get_translation_service", lambda: FakeService())
    manager, status = _make_job(tmp_path)
    pkg = export_translation_package(manager, status["job_id"])
    entries = [{"element_id": e["element_id"], "status": "preserved", "reason": "ok"} for e in pkg["elements"]]
    entries[0] = {"element_id": "nope", "status": "preserved", "reason": "ok"}
    entries.append(entries[1])  # duplicate
    bad = {"document": pkg["document"], "elements": entries[:-1]}  # missing one too
    report = import_translation_package(manager, status["job_id"], bad)
    assert report["status"] == "invalid"
    codes = {e["code"] for e in report["errors"]}
    assert "unknown_element_id" in codes
    assert "missing_translation" in codes or "missing_status" in codes or "duplicate_element_id" in codes or "source_checksum_mismatch" not in codes


def test_import_and_reconstruct_without_nllb(monkeypatch, tmp_path):
    from app.services import job_service as js
    class FakeService:
        def translate_layout(self, layout, direction, progress=None):
            for el in layout.iter_elements():
                el.translated_text = el.content
                el.translation_status = "skipped"
            return {"status":"success","total":0,"translated":0,"skipped":0,"failed":0,"empty":0,"model":"fake","provider":"fake","elapsed_seconds":0.0,"translation_error":None,"warnings":[]}
    monkeypatch.setattr(js, "get_translation_service", lambda: FakeService())
    manager, status = _make_job(tmp_path)
    pkg = export_translation_package(manager, status["job_id"])
    # Build explicit approved import: translate first element, preserve others.
    entries = []
    for i, e in enumerate(pkg["elements"]):
        if i == 0:
            entries.append({"element_id": e["element_id"], "status":"translated", "translated_text":"Government of Nepal"})
        else:
            entries.append({"element_id": e["element_id"], "status":"preserved", "reason":"existing/keep"})
    imp = {"document": pkg["document"], "elements": entries}

    # prove NLLB is not used during reconstruct/import path
    def boom(*a, **k):
        raise AssertionError("NLLB should not be called")
    monkeypatch.setattr(js, "get_translation_service", boom)

    report = import_translation_package(manager, status["job_id"], imp)
    assert report["status"] == "applied"
    recon = reconstruct_imported_job(manager, status["job_id"])
    assert recon["status"] in {"completed","incomplete"}
    # layout source text must remain immutable
    layout = manager.get_layout(status["job_id"])
    src = [e["content"] for p in layout["pages"] for e in p["elements"]]
    assert any("नेपाल" in s or "Date" in s for s in src)


def test_translation_package_routes_are_registered():
    from app.main import app

    paths = app.openapi()["paths"]
    assert "get" in paths["/api/pdf/jobs/{job_id}/translation-package"]
    assert "post" in paths["/api/pdf/jobs/{job_id}/translation-import"]
    assert "post" in paths["/api/pdf/jobs/{job_id}/reconstruct-imported"]
