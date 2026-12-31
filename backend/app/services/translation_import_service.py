from __future__ import annotations

import time
from typing import Any

from app.services.layout_service import DocumentLayout
from app.services import reconstruction_service, translation_package_service
from app.services.job_service import JobError, JobManager, JobNotReadyError, _validate_reconstructed_pdf, _merge_reconstruction_metrics, _reconstruction_summary, _write_atomic, _dedupe


class PackageJobError(JobError):
    pass


def _layout_from_job(manager: JobManager, job_id: str) -> DocumentLayout:
    payload = manager.get_layout(job_id)
    return DocumentLayout.from_dict(payload)


def export_translation_package(manager: JobManager, job_id: str) -> dict:
    job = manager._record_or_restore(job_id)
    if job.layout is None:
        try:
            job.layout = _layout_from_job(manager, job_id)
        except Exception as exc:
            raise JobNotReadyError("Layout is not available for this job.") from exc
    original = (manager._job_dir(job_id) / "original.pdf").read_bytes()
    return translation_package_service.build_translation_package(
        layout=job.layout,
        original_pdf_bytes=original,
        filename=job.filename,
        direction=job.direction,
    )


def import_translation_package(manager: JobManager, job_id: str, package: dict) -> dict:
    job = manager._record_or_restore(job_id)
    if job.layout is None:
        try:
            job.layout = _layout_from_job(manager, job_id)
        except Exception as exc:
            raise JobNotReadyError("Layout is not available for this job.") from exc
    original = (manager._job_dir(job_id) / "original.pdf").read_bytes()
    parsed, errors, entry_by_id, warnings = translation_package_service.validate_import_package(
        package=package,
        layout=job.layout,
        original_pdf_bytes=original,
        expected_direction=job.direction,
    )
    report = {
        "status": "invalid" if errors else "valid",
        "errors": errors,
        "warnings": warnings,
        "document_id": parsed.document.document_id,
        "source_sha256": parsed.document.source_sha256,
        "total_elements": sum(len(p.elements) for p in job.layout.pages),
        "applied_entries": len(entry_by_id),
    }
    if errors:
        return report

    counts = translation_package_service.apply_import_to_layout(
        layout=job.layout,
        entry_by_id=entry_by_id,
        direction=job.direction,
    )
    manager._persist_layout(job, job.layout)
    with job.lock:
        job.translation = {
            **(job.translation or {}),
            "status": "imported",
            "provider": "external",
            "model": "external-translation-package",
            "translated": counts.get("translated", 0),
            "skipped": counts.get("preserved", 0) + counts.get("excluded", 0),
            "failed": counts.get("review_required", 0) + counts.get("failed", 0),
            "total": sum(len(p.elements) for p in job.layout.pages),
        }
        job.warnings = list(dict.fromkeys([*(job.warnings or []), *warnings]))
        job.updated_at = time.time()
    manager._persist(job)
    report["status"] = "applied"
    report["counts"] = counts
    report["layout_available"] = True
    return report


def _completeness_report(layout: Any, direction: str) -> dict:
    issues = []
    total = 0
    translated = preserved = excluded = failed = missing = 0
    for element in layout.iter_elements():
        total += 1
        status = getattr(element, "translation_status", "pending")
        text = (getattr(element, "translated_text", None) or "").strip()
        src = (getattr(element, "content", "") or "").strip()
        notes = " ".join(getattr(element, "notes", []) or [])
        if status == "success" and text:
            translated += 1
        elif status == "skipped":
            if "Excluded by external review" in notes:
                excluded += 1
            else:
                preserved += 1
        elif status == "failed":
            failed += 1
            issues.append({"severity":"critical","code":"element_failed","message":f"Element {element.id} failed/import unresolved.","page_number":element.page_number,"element_id":element.id})
        else:
            missing += 1
            issues.append({"severity":"critical","code":"missing_status","message":f"Element {element.id} has no approved translation/import status.","page_number":element.page_number,"element_id":element.id})
        if status == "success" and not text:
            issues.append({"severity":"critical","code":"empty_translation","message":f"Element {element.id} is marked translated but has empty text.","page_number":element.page_number,"element_id":element.id})
        if src and status not in {"success","skipped","failed","empty"}:
            issues.append({"severity":"critical","code":"unaccounted_element","message":f"Element {element.id} is not accounted for.","page_number":element.page_number,"element_id":element.id})
    return {
        "status": "ok" if not issues else "incomplete",
        "total_elements": total,
        "translated": translated,
        "preserved": preserved,
        "excluded": excluded,
        "failed": failed,
        "missing": missing,
        "issues": issues,
    }


def reconstruct_imported_job(manager: JobManager, job_id: str) -> dict:
    """Reconstruct using imported layout translations only. No NLLB/Gemini calls."""
    job = manager._record_or_restore(job_id)
    if job.layout is None:
        try:
            job.layout = _layout_from_job(manager, job_id)
        except Exception as exc:
            raise JobNotReadyError("Layout is not available for this job.") from exc
    original = (manager._job_dir(job_id) / "original.pdf").read_bytes()
    completeness = _completeness_report(job.layout, job.direction)
    if completeness["status"] != "ok":
        with job.lock:
            job.status = "failed"
            job.stage = "validation"
            job.message = "Imported translation package is incomplete; reconstruction blocked."
            job.download_available = False
            job.updated_at = time.time()
            job.warnings = _dedupe([*(job.warnings or []), *[i["message"] for i in completeness["issues"]]])
        manager._persist(job)
        return {"status": "incomplete", "completeness": completeness}

    result = reconstruction_service.reconstruct_document(original, job.layout, settings=manager.settings, progress=None)
    validation, validation_warnings = _validate_reconstructed_pdf(original, result.content, job.layout, require_translated_text=True)
    _merge_reconstruction_metrics(validation, result)
    _write_atomic(manager._translated_path(job.id), result.content)
    with job.lock:
        job.reconstruction = _reconstruction_summary(result, validation)
        job.warnings = _dedupe([*(job.warnings or []), *result.warnings, *validation_warnings])
        job.translated_preview_available = True
        job.download_available = True
        job.status = "completed"
        job.stage = "completed"
        job.message = "Imported translations reconstructed without NLLB/Gemini."
        job.progress = 100.0
        job.updated_at = time.time()
        job.finished_at = job.updated_at
    manager._persist_layout(job, job.layout)
    manager._persist(job)
    return {
        "status": "completed",
        "completeness": completeness,
        "validation": validation,
        "download_url": f"/api/pdf/jobs/{job.id}/download",
        "layout_url": f"/api/pdf/jobs/{job.id}/layout",
    }

