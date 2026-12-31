"""Benchmark Nepali<->English translation engines against a reference file.

This tool is deliberately separate from the conversion job:

* it never runs during a normal PDF conversion;
* it requires an explicit ``--reference`` file and ``--run`` flag;
* it reports corpus metrics plus protected-value and terminology checks;
* it refuses to present an exploratory (not human-reviewed) corpus as a
  quality ranking.

Reference file format (JSON)::

    {
      "version": 1,
      "reviewed": false,
      "direction": "ne_to_en",
      "cases": [
        {
          "id": "admin-001",
          "source": "नगरपालिकाको नाम: काठमाडौं",
          "reference": "Municipality name: Kathmandu",
          "domain": "admin",
          "protected": ["Kathmandu"],
          "terminology": {"नगरपालिका": "Municipality"}
        }
      ]
    }

Run from the backend directory::

    python -m tools.benchmark_translation --reference path/to/reference.json --run
    python -m tools.benchmark_translation --reference ... --run \
        --provider hplt --model path/to/converted-hplt

Metrics are only as meaningful as the reference corpus.  A ``reviewed`` value
of ``false`` means the file is synthetic or unreviewed; the tool then labels the
report exploratory and never claims a model ranking.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from app.config import get_settings
from app.services.translation_models import create_engine
from app.services.translation_service import TranslationService


def _load_reference(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
        raise ValueError("Reference file must contain a 'cases' array.")
    direction = payload.get("direction", "ne_to_en")
    if direction not in {"ne_to_en", "en_to_ne"}:
        raise ValueError("Reference 'direction' must be ne_to_en or en_to_ne.")
    reviewed = payload.get("reviewed", False)
    if not isinstance(reviewed, bool):
        raise ValueError("Reference 'reviewed' must be a boolean.")
    review_metadata = payload.get("review_metadata")
    if reviewed:
        if not isinstance(review_metadata, dict) or any(
            not str(review_metadata.get(field, "")).strip()
            for field in ("reviewer", "review_date", "method")
        ):
            raise ValueError(
                "Reviewed references require reviewer, review_date, and method "
                "under 'review_metadata'."
            )
        if not payload["cases"]:
            raise ValueError("A reviewed corpus must contain at least one case.")
    reviewed_elements: set[tuple[str, int, str]] = set()
    for index, case in enumerate(payload["cases"]):
        if not isinstance(case, dict) or not str(case.get("source", "")).strip():
            raise ValueError(f"Case {index} is missing a non-empty source.")
        if reviewed:
            if not str(case.get("reference", "")).strip():
                raise ValueError(
                    f"Reviewed case {index} is missing a non-empty reference."
                )
            if not str(case.get("document_id", "")).strip():
                raise ValueError(
                    f"Reviewed case {index} is missing a document_id."
                )
            if not str(case.get("element_id", "")).strip():
                raise ValueError(
                    f"Reviewed case {index} is missing an element_id."
                )
            page_number = case.get("page_number")
            if (
                not isinstance(page_number, int)
                or isinstance(page_number, bool)
                or page_number < 1
            ):
                raise ValueError(
                    f"Reviewed case {index} requires a positive integer page_number."
                )
            element_key = (
                str(case["document_id"]).strip(),
                page_number,
                str(case["element_id"]).strip(),
            )
            if element_key in reviewed_elements:
                raise ValueError(
                    f"Reviewed case {index} duplicates a document/page/element ID."
                )
            reviewed_elements.add(element_key)
    return payload


def _reference_corpus_metadata(reference: dict) -> dict:
    documents = sorted({
        str(case["document_id"])
        for case in reference["cases"]
        if case.get("document_id")
    })
    return {
        "corpus_id": reference.get("corpus_id"),
        "version": reference.get("version"),
        "reviewed": reference.get("reviewed") is True,
        "review_metadata": (
            reference.get("review_metadata")
            if reference.get("reviewed") is True
            else None
        ),
        "document_count": len(documents),
        "document_ids": documents,
    }


def _token_f1(hypothesis: str, reference: str) -> float:
    hyp = hypothesis.casefold().split()
    ref = reference.casefold().split()
    if not hyp and not ref:
        return 1.0
    if not hyp or not ref:
        return 0.0
    from collections import Counter

    common = Counter(hyp) & Counter(ref)
    overlap = sum(common.values())
    if not overlap:
        return 0.0
    precision = overlap / len(hyp)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def _corpus_metrics(hypotheses: list[str], references: list[str]) -> dict:
    metrics: dict = {}
    if not references:
        return metrics
    try:  # Optional dependency.
        import sacrebleu

        metrics["bleu"] = round(
            sacrebleu.corpus_bleu(hypotheses, [references]).score, 3
        )
        metrics["chrf"] = round(
            sacrebleu.corpus_chrf(hypotheses, [references]).score, 3
        )
        metrics["metric_source"] = "sacrebleu"
    except Exception:
        metrics["sacrebleu_available"] = False
    metrics["token_f1_mean"] = round(
        sum(_token_f1(h, r) for h, r in zip(hypotheses, references))
        / len(references),
        4,
    )
    metrics["exact_match_rate"] = round(
        sum(h.strip() == r.strip() for h, r in zip(hypotheses, references))
        / len(references),
        4,
    )
    return metrics


def _case_checks(case: dict, hypothesis: str) -> dict:
    preserved = {
        value: value.casefold() in hypothesis.casefold()
        for value in case.get("protected", [])
    }
    terminology = {
        preferred: preferred.casefold() in hypothesis.casefold()
        for preferred in (case.get("terminology") or {}).values()
    }
    return {
        "protected_preserved": preserved,
        "terminology_applied": terminology,
        "protected_ok": all(preserved.values()),
        "terminology_ok": all(terminology.values()),
    }


def run_benchmark(
    reference: dict,
    *,
    provider: str,
    model: str | None,
) -> dict:
    settings = get_settings()
    overrides = {"translation_provider": provider}
    if model:
        overrides["translation_model"] = model
    settings = replace(settings, **overrides)

    engine = create_engine(settings)
    service = TranslationService(engine=engine, settings=settings)
    direction = reference.get("direction", "ne_to_en")
    cases = reference["cases"]
    rows: list[dict] = []
    hypotheses: list[str] = []
    references: list[str] = []

    try:
        for case in cases:
            outcome = service.translate_text(
                case["source"],
                direction,
                contexts={case["domain"]} if case.get("domain") else None,
            )
            hypothesis = outcome.text or ""
            expected = case.get("reference") or ""
            checks = _case_checks(case, hypothesis)
            rows.append(
                {
                    "id": case.get("id"),
                    "document_id": case.get("document_id"),
                    "page_number": case.get("page_number"),
                    "element_id": case.get("element_id"),
                    "source": case["source"],
                    "reference": expected,
                    "hypothesis": hypothesis,
                    "status": outcome.status,
                    "error": outcome.error,
                    **checks,
                }
            )
            if expected:
                hypotheses.append(hypothesis)
                references.append(expected)
    finally:
        unload = getattr(engine, "unload", None)
        if callable(unload):
            unload()

    metrics = _corpus_metrics(hypotheses, references) if references else {}
    reviewed = bool(reference.get("reviewed"))
    return {
        "provider": service.provider_name,
        "model": service.model_name,
        "direction": direction,
        "reviewed": reviewed,
        "reference_corpus": _reference_corpus_metadata(reference),
        "quality_claim": (
            "reference-corpus metrics; confirm with a human reviewer"
            if reviewed
            else "EXPLORATORY ONLY: the reference corpus is not human-reviewed, "
            "so these numbers must not be used to rank models or claim accuracy."
        ),
        "case_count": len(cases),
        "translated_cases": sum(row["status"] == "success" for row in rows),
        "protected_ok_cases": sum(row["protected_ok"] for row in rows),
        "terminology_ok_cases": sum(row["terminology_ok"] for row in rows),
        "metrics": metrics,
        "cases": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--provider", default="nllb")
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually load the model and translate. Without this flag the "
        "reference file is validated and reported only.",
    )
    args = parser.parse_args(argv)

    reference = _load_reference(args.reference)
    if not args.run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "direction": reference.get("direction", "ne_to_en"),
                    "case_count": len(reference["cases"]),
                    "reviewed": reference.get("reviewed", False),
                    "reference_corpus": _reference_corpus_metadata(reference),
                    "next": "Re-run with --run to load the model and translate.",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    report = run_benchmark(
        reference, provider=args.provider, model=args.model
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
