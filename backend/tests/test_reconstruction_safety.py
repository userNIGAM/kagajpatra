from __future__ import annotations

import io

import pymupdf
from PIL import Image, ImageDraw

from app.config import get_settings
from app.services.layout_service import DocumentLayout, FontInfo, LayoutElement, LayoutPage
from app.services.reconstruction_service import reconstruct_document


def _scanned_pdf(text="Hello", size=(1200, 400)):
    img = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((80, 120), text, fill=(0, 0, 0))
    # table line to detect vector drawing intersections in some tests
    buf = io.BytesIO(); img.save(buf, format="PNG")
    doc = pymupdf.open(); page = doc.new_page(width=size[0]/2, height=size[1]/2)
    page.insert_image(page.rect, stream=buf.getvalue())
    content = doc.tobytes(); doc.close(); return content


def _layout_with_elements(elements, page_w=600, page_h=200):
    page = LayoutPage(page_number=1, width=page_w, height=page_h, rotation=0, page_type="scanned", source="ocr", elements=elements)
    return DocumentLayout(document_id="doc-test", filename="scan.pdf", total_pages=1, pages=[page], metadata={})


def _ocr_element(eid, text, bbox, confidence=0.9, translated=None):
    return LayoutElement(
        id=eid, page_number=1, type="text", content=text, bbox=tuple(bbox), source="ocr",
        font=FontInfo(name="NotoSansDevanagari", size=12, color=0, flags=0),
        confidence=confidence, alignment="left", block_number=1, line_number=1,
        translated_text=translated if translated is not None else f"T:{text}",
        translation_status="success", detected_language="nepali",
        lines=[], spans=[], notes=[],
    )


def _count_redact_annots(pdf_bytes):
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        n = 0
        for page in doc:
            # after apply_redactions annotations are consumed; count by drawings/fill rects not reliable.
            # but we can inspect via saved pre-apply? not possible. use metadata instead.
            n += len(list(page.annots() or []))
        return n
    finally:
        doc.close()


def test_low_confidence_ocr_element_not_redacted_or_inserted():
    pdf = _scanned_pdf()
    el = _ocr_element("p1-e1", "नेपाल", [40, 50, 120, 70], confidence=0.2, translated="Nepal")
    layout = _layout_with_elements([el])
    res = reconstruct_document(pdf, layout, settings=get_settings())
    decisions = res.metadata.get("ocr_safety_decisions", [])
    assert decisions, decisions
    d = decisions[0]
    assert d["element_id"] == "p1-e1"
    assert d["eligible_redaction"] is False
    assert d["redaction_annots_created"] == 0
    assert d["reason"] == "low_confidence"
    assert "[SAFETY_GUARD]" in "\n".join(res.warnings)
    # translated text should not be inserted
    out = pymupdf.open(stream=res.content, filetype="pdf")
    text = out[0].get_text("text")
    out.close()
    assert "Nepal" not in text


def test_oversized_ocr_element_not_redacted():
    pdf = _scanned_pdf(size=(1200, 1200))
    el = _ocr_element("p1-eBIG", "garbage", [10, 100, 560, 500], confidence=0.9, translated="BAD")
    layout = _layout_with_elements([el], page_w=600, page_h=600)
    res = reconstruct_document(pdf, layout, settings=get_settings())
    d = res.metadata["ocr_safety_decisions"][0]
    assert d["reason"] == "oversized_bbox"
    assert d["redaction_annots_created"] == 0
    out = pymupdf.open(stream=res.content, filetype="pdf")
    assert "BAD" not in out[0].get_text("text")
    out.close()


def test_neighbor_overlap_prevents_redaction():
    pdf = _scanned_pdf(size=(1200, 400))
    # two elements whose boxes overlap badly
    e1 = _ocr_element("p1-e1", "नाम", [40, 50, 120, 70], confidence=0.9, translated="Name")
    e2 = _ocr_element("p1-e2", "ठेगाना", [60, 55, 140, 75], confidence=0.9, translated="Address")
    layout = _layout_with_elements([e1, e2])
    res = reconstruct_document(pdf, layout, settings=get_settings())
    decisions = {d["element_id"]: d for d in res.metadata.get("ocr_safety_decisions", [])}
    assert any(d["reason"] in {"overlaps_neighbor_text", "no_safe_redaction_rect", "oversized_bbox", "low_confidence"} or d["redaction_annots_created"] == 0 for d in decisions.values())
    out = pymupdf.open(stream=res.content, filetype="pdf")
    txt = out[0].get_text("text")
    out.close()
    # unsafe overlap should not insert translated text
    assert "Name" not in txt and "Address" not in txt


def test_safe_small_ocr_element_can_be_reconstructed():
    pdf = _scanned_pdf()
    # Use a small bbox likely not intersecting vector drawings in plain image page.
    el = _ocr_element("p1-e1", "नेपाल", [40, 50, 100, 68], confidence=0.95, translated="Nepal")
    layout = _layout_with_elements([el])
    res = reconstruct_document(pdf, layout, settings=get_settings())
    decisions = res.metadata.get("ocr_safety_decisions", [])
    assert decisions
    d = decisions[0]
    # On image-only page there are no vector drawings; should be eligible.
    assert d["reason"] == "eligible"
    assert d["redaction_annots_created"] >= 1
    out = pymupdf.open(stream=res.content, filetype="pdf")
    text = out[0].get_text("text")
    out.close()
    assert "Nepal" in text


def test_signature_overlap_preserves_candidate():
    pdf = _scanned_pdf()
    # Signature region overlaps text element bbox
    sig = type("Sig", (), {"id":"p1-sig-0","bbox":[40,50,140,90],"status":"candidate","confidence":0.9})()
    layout = _layout_with_elements([], page_w=600, page_h=200)
    layout.pages[0].signature_regions = [sig]
    # add protected text element overlapping
    layout.pages[0].elements = [_ocr_element("p1-e1","नाम",[45,55,90,70],0.95,"Name")]
    res = reconstruct_document(pdf, layout, settings=get_settings())
    sigd = res.metadata.get("signature_safety_decisions", [])
    assert any(d["action"] == "preserved" and d["reason"] == "overlaps_unrelated_text" for d in sigd)
    assert "Signature candidate p1-sig-0 overlaps unrelated text/content" in "\n".join(res.warnings)


def test_safe_signature_still_replaced():
    pdf = _scanned_pdf()
    sig = type("Sig", (), {"id":"p1-sig-0","bbox":[400,120,520,160],"status":"candidate","confidence":0.9})()
    layout = _layout_with_elements([], page_w=600, page_h=200)
    layout.pages[0].signature_regions = [sig]
    res = reconstruct_document(pdf, layout, settings=get_settings())
    sigd = res.metadata.get("signature_safety_decisions", [])
    assert any(d["action"] == "redacted" for d in sigd)
    out = pymupdf.open(stream=res.content, filetype="pdf")
    assert "[signature]" in out[0].get_text("text")
    out.close()


def test_job_reconstruction_summary_exposes_safety_decisions():
    from app.services.job_service import _reconstruction_summary

    class _Result:
        page_count = 1
        elements_inserted = 2
        elements_skipped = 1
        output_size = 1234
        elapsed_seconds = 0.5
        metadata = {
            "ocr_safety_decisions": [
                {"element_id": "p1-e1", "eligible_redaction": True, "redaction_annots_created": 2, "reason": "eligible"},
                {"element_id": "p1-e2", "eligible_redaction": False, "redaction_annots_created": 0, "reason": "low_confidence"},
            ],
            "signature_safety_decisions": [
                {"id": "p1-signature-0", "action": "preserved", "reason": "overlaps_unrelated_text"},
            ],
        }

    summary = _reconstruction_summary(_Result(), {"status": "passed", "overlap_count": 0})
    safety = summary["safety_decisions"]
    assert safety["ocr"]["total"] == 2
    assert safety["ocr"]["eligible"] == 1
    assert safety["ocr"]["preserved"] == 1
    assert safety["ocr"]["redaction_annots_created"] == 2
    assert safety["ocr"]["reasons"]["low_confidence"] == 1
    assert safety["signatures"]["preserved"] == 1
    assert safety["signatures"]["redacted"] == 0
