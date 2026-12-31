"""Tests for the offline benchmark tool (no model is loaded)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.benchmark_translation import (
    _case_checks,
    _load_reference,
    _reference_corpus_metadata,
    main,
)


REFERENCE = Path(__file__).resolve().parents[1] / "tools" / "reference_example.json"


def test_example_reference_is_valid_and_unreviewed():
    reference = _load_reference(REFERENCE)
    assert reference["reviewed"] is False
    assert reference["cases"]
    assert all(case["source"].strip() for case in reference["cases"])


def test_dry_run_does_not_load_a_model(capsys):
    exit_code = main(["--reference", str(REFERENCE)])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["case_count"] == len(_load_reference(REFERENCE)["cases"])
    assert payload["reviewed"] is False
    assert payload["reference_corpus"]["reviewed"] is False
    assert payload["reference_corpus"]["document_count"] == 0


def test_case_checks_flag_missing_protected_values_and_terminology():
    case = {
        "protected": ["125,000"],
        "terminology": {"बजेट": "Budget"},
    }
    checks = _case_checks(case, "Total budget 125000")
    assert checks["protected_ok"] is False
    assert checks["terminology_ok"] is True


def test_invalid_reference_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"cases": [{"source": " "}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        _load_reference(path)


def test_reviewed_corpus_requires_review_provenance_and_document_elements(tmp_path):
    payload = {
        "version": 1,
        "corpus_id": "reviewed-ne-docs-v1",
        "reviewed": True,
        "review_metadata": {
            "reviewer": "Qualified Nepali-English reviewer",
            "review_date": "2026-12-07",
            "method": "Element-by-element review against source PDF",
        },
        "direction": "ne_to_en",
        "cases": [
            {
                "id": "doc-001-p1-e1",
                "document_id": "doc-001",
                "page_number": 1,
                "element_id": "p1-e1",
                "source": "हामीले कागजात प्राप्त गर्यौं।",
                "reference": "We received the document.",
            }
        ],
    }
    path = tmp_path / "reviewed.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    reference = _load_reference(path)

    assert _reference_corpus_metadata(reference) == {
        "corpus_id": "reviewed-ne-docs-v1",
        "version": 1,
        "reviewed": True,
        "review_metadata": payload["review_metadata"],
        "document_count": 1,
        "document_ids": ["doc-001"],
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("reviewed", "false", "must be a boolean"),
        ("review_metadata", None, "require reviewer"),
    ],
)
def test_unverifiable_review_claim_is_rejected(tmp_path, field, value, message):
    payload = {
        "reviewed": True,
        "review_metadata": {
            "reviewer": "Reviewer",
            "review_date": "2026-12-07",
            "method": "Compared against source",
        },
        "cases": [
            {
                "source": "नेपाली स्रोत",
                "reference": "Human reference.",
                "document_id": "doc-001",
                "page_number": 1,
                "element_id": "p1-e1",
            }
        ],
    }
    payload[field] = value
    path = tmp_path / "bad-reviewed.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _load_reference(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("reference", "", "non-empty reference"),
        ("document_id", "", "document_id"),
        ("page_number", 0, "positive integer page_number"),
        ("element_id", "", "element_id"),
    ],
)
def test_reviewed_case_requires_source_traceability(
    tmp_path, field, value, message
):
    payload = {
        "reviewed": True,
        "review_metadata": {
            "reviewer": "Reviewer",
            "review_date": "2026-12-07",
            "method": "Compared against source",
        },
        "cases": [
            {
                "source": "नेपाली स्रोत",
                "reference": "Human reference.",
                "document_id": "doc-001",
                "page_number": 1,
                "element_id": "p1-e1",
            }
        ],
    }
    payload["cases"][0][field] = value
    path = tmp_path / "bad-case.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _load_reference(path)


def test_reviewed_corpus_rejects_empty_or_duplicate_document_elements(tmp_path):
    base = {
        "reviewed": True,
        "review_metadata": {
            "reviewer": "Reviewer",
            "review_date": "2026-12-07",
            "method": "Compared against source",
        },
        "cases": [],
    }
    path = tmp_path / "empty.json"
    path.write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(ValueError, match="at least one case"):
        _load_reference(path)

    case = {
        "source": "नेपाली स्रोत",
        "reference": "Human reference.",
        "document_id": "doc-001",
        "page_number": 1,
        "element_id": "p1-e1",
    }
    base["cases"] = [case, dict(case)]
    path.write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicates"):
        _load_reference(path)
