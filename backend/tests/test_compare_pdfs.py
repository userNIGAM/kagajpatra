"""Tests for the visual PDF comparison tool."""

from __future__ import annotations

import json

import pymupdf

from tools.compare_pdfs import compare_pdfs


def _make_pdf(path, *, extra_visual: bool) -> None:
    document = pymupdf.open()
    page = document.new_page(width=200, height=200)
    page.insert_text((20, 40), "Hello", fontsize=12)
    if extra_visual:
        page.draw_rect((20, 100, 80, 140), color=(1, 0, 0), fill=(1, 0, 0))
    document.save(path)
    document.close()


def test_identical_pdfs_have_zero_difference(tmp_path):
    original = tmp_path / "original.pdf"
    copy = tmp_path / "copy.pdf"
    _make_pdf(original, extra_visual=False)
    _make_pdf(copy, extra_visual=False)

    report = compare_pdfs(original, copy)

    assert report["page_count_match"] is True
    page = report["page_reports"][0]
    assert page["geometry_match"] is True
    assert page["compared"] is True
    assert page["overall_mean_absolute_difference"] == 0.0


def test_non_text_change_is_detected_outside_masked_text(tmp_path):
    original = tmp_path / "original.pdf"
    changed = tmp_path / "changed.pdf"
    layout = tmp_path / "layout.json"
    _make_pdf(original, extra_visual=False)
    _make_pdf(changed, extra_visual=True)
    layout.write_text(
        json.dumps(
            {
                "pages": [
                    {
                        "elements": [
                            {
                                "bbox": [10, 20, 120, 50],
                                "translation_status": "success",
                            }
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    report = compare_pdfs(
        original,
        changed,
        layout_path=layout,
        diff_dir=tmp_path / "diffs",
    )

    page = report["page_reports"][0]
    assert page["overall_mean_absolute_difference"] > 0
    assert page["non_text_boxes_masked"] == 1
    assert page["non_text_mean_absolute_difference"] is not None
    assert page["non_text_mean_absolute_difference"] > 0
    assert (tmp_path / "diffs" / "page-001-diff.png").is_file()
