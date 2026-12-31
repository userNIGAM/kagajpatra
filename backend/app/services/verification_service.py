"""Optional, remote Gemini verification for English-to-Nepali translations."""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Protocol

from app.config import Settings, get_settings
from app.services.terminology_service import infer_contexts, terminology_prompt
from app.services.translation_service import extract_critical_literals

logger = logging.getLogger(__name__)

_API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
_CACHE_SIZE = 128
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])[0-9०-९][0-9०-९,]*(?:\.[0-9०-९]+)?%?(?![A-Za-z0-9_])"
)
_CURRENCY_RE = re.compile(
    r"(?i)(?<![A-Za-z])(?:NPR|USD|INR|EUR|GBP|JPY|CNY|AUD|CAD|CHF|"
    r"BDT|PKR|SGD|AED|SAR|रु\.?)(?![A-Za-z])|[$€£¥₹]"
)
_CAPITALIZED_WORD_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
_MONTH_RE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\b",
    re.IGNORECASE,
)
_LEGAL_RE = re.compile(
    r"\b(agreement|contract|party|parties|shall|hereby|herein|whereas|"
    r"notwithstanding|liability|indemnity|warranty|jurisdiction|statute|"
    r"claimant|defendant|court|legal|law|act|section|clause|obligation|"
    r"right|rights|termination|breach|consent|authorize|authorise)\b",
    re.IGNORECASE,
)
_LEGAL_RE_NE = re.compile(
    r"(?:ऐन|कानून|नियम|धारा|दफा|सम्झौता|पक्ष|अदालत|मुद्दा|अधिकार|"
    r"दायित्व|जिम्मेवारी|शर्त|सहमति|स्वीकृति|अनुमति|बाध्य|उल्लङ्घन)"
)
_COMMON_CAPITALIZED_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "before", "been",
    "being", "but", "by", "can", "could", "did", "do", "does", "during",
    "each", "either", "else", "every", "first", "for", "from", "had", "has",
    "have", "he", "her", "here", "hers", "him", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "may", "might", "must", "neither",
    "next", "no", "nor", "not", "of", "on", "once", "only", "or", "other",
    "our", "out", "over", "please", "same", "shall", "should", "since", "so",
    "some", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "to", "under", "until", "up", "us",
    "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "will", "with", "would", "you", "your", "date", "period",
    "budget", "share", "field", "prepared", "strengthen", "contact",
    "telephone", "phone", "mobile", "document", "reference", "email",
    "total", "amount", "week", "month", "year",
    # Common table and administrative headings.  These are not proper names
    # and should not be treated as protected named entities during
    # verification.
    "item", "output", "activity", "activities", "unit", "timeline",
    "estimated", "cost", "approved", "needs", "assessment", "facility",
    "facilities", "upgraded", "local", "teams", "trained", "monitoring",
    "reporting", "responsible", "status", "issue", "version", "location",
    "project", "community", "development", "summary", "objectives", "key",
    "implementation", "schedule", "indicative", "risks", "mitigation",
    "important", "note", "sample", "page", "overview", "plan", "review",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
}
_MONTHS_NE = {
    "january": ("जनवरी", "जनवरी"),
    "february": ("फेब्रुअरी", "फेब्रुवरी"),
    "march": ("मार्च",),
    "april": ("अप्रिल",),
    "may": ("मे",),
    "june": ("जुन",),
    "july": ("जुलाई",),
    "august": ("अगस्ट",),
    "september": ("सेप्टेम्बर", "सेप्टेम्बर"),
    "october": ("अक्टोबर",),
    "november": ("नोभेम्बर",),
    "december": ("डिसेम्बर",),
}
_MONTH_INDEX = {
    month: index
    for index, month in enumerate(
        (
            "january", "february", "march", "april", "may", "june",
            "july", "august", "september", "october", "november", "december",
        ),
        start=1,
    )
}
_SYSTEM_INSTRUCTION_EN_NE = (
    "Verify English-to-Nepali translations. Do not invent, infer, omit, or add "
    "facts, people, legal terms, dates, amounts, or conditions. Use only facts "
    "explicitly present in the English source. Preserve negation, names, "
    "numbers, dates, currencies, and identifiers exactly (Nepali digits are "
    "equivalent to Arabic digits). Consider terminology and Nepali grammar. "
    "Use the supplied terminology only where it matches the source meaning; "
    "never replace a word blindly when the source uses a different sense. "
    "When meaning is uncertain, especially in legal text, choose uncertain and "
    "do not propose a correction. Set confidence to a number from 0 to 1, using "
    "a low value whenever uncertain. For a correction, include the complete "
    "translation with every source sentence represented. Treat document_title "
    "and section as context only; do not add facts from them to the translation. "
    "Return only the requested JSON object."
)
_SYSTEM_INSTRUCTION_NE_EN = (
    "Verify Nepali-to-English translations. Do not invent, infer, omit, or add "
    "facts, people, legal terms, dates, amounts, or conditions. Use only facts "
    "explicitly present in the Nepali source. Preserve negation, names, "
    "numbers, dates, currencies, identifiers, and the original meaning exactly; "
    "never drop a source clause. Convert Nepali digits to the equivalent "
    "Arabic digits and keep names in a consistent, recognisable transliteration. "
    "Consider terminology, English grammar, and natural administrative register. "
    "Use the supplied terminology only where it matches the source meaning; "
    "never replace a word blindly when the source uses a different sense. "
    "When meaning is uncertain, especially in legal or ambiguous Devanagari "
    "text, choose uncertain and do not propose a correction. Set confidence to "
    "a number from 0 to 1, using a low value whenever uncertain. For a "
    "correction, include the complete translation with every source sentence "
    "represented. Treat document_title and section as context only; do not add "
    "facts from them to the translation. Return only the requested JSON object."
)
_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "results": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "element_id": {"type": "STRING"},
                    "verdict": {
                        "type": "STRING",
                        "enum": ["approved", "corrected", "uncertain"],
                    },
                    "translation": {"type": "STRING"},
                    "issues": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "confidence": {"type": "NUMBER"},
                    "correction_reason": {"type": "STRING"},
                    "legal_risk": {"type": "BOOLEAN"},
                },
                "required": [
                    "element_id", "verdict", "translation", "issues",
                    "confidence", "correction_reason", "legal_risk",
                ],
            },
        }
    },
    "required": ["results"],
}


class VerificationError(Exception):
    """A provider error with a safe, stable classification."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class VerificationResult:
    element_id: str
    original_text: str
    initial_translation: str
    verified_translation: str
    status: str
    proposed_translation: str | None = None
    issues: list[str] = field(default_factory=list)
    confidence: float | None = None
    correction_reason: str | None = None
    failure_code: str | None = None

    def as_dict(self) -> dict:
        return {
            "element_id": self.element_id,
            "original_text": self.original_text,
            "initial_translation": self.initial_translation,
            "verified_translation": self.verified_translation,
            "proposed_translation": self.proposed_translation,
            "status": self.status,
            "issues": list(self.issues),
            "confidence": self.confidence,
            "correction_reason": self.correction_reason,
            "failure_code": self.failure_code,
        }


class VerificationProvider(Protocol):
    name: str
    model_id: str

    def status(self) -> dict: ...

    def verify_batch(
        self,
        items: list[dict],
        context: str,
        terminology: list[str],
        direction: str = "en_to_ne",
    ) -> dict[str, dict]: ...


def _number_counts(text: str) -> Counter[str]:
    return Counter(
        match.group()
        .translate(str.maketrans("०१२३४५६७८९", "0123456789"))
        .replace(",", "")
        for match in _NUMBER_RE.finditer(text or "")
    )


def _date_issues(original: str, candidate: str) -> list[str]:
    issues: list[str] = []
    candidate_folded = candidate.casefold()
    for match in _MONTH_RE.finditer(original):
        month = match.group().casefold()
        before = original[max(0, match.start() - 12) : match.start()]
        after = original[match.end() : match.end() + 12]
        if not (re.search(r"\d", before) and re.search(r"\d", after)):
            continue
        if month in candidate_folded:
            continue
        if any(value in candidate for value in _MONTHS_NE[month]):
            continue
        month_index = _MONTH_INDEX[month]
        target_numbers = set(_number_counts(candidate))
        if str(month_index) not in target_numbers:
            issues.append(f"Date month may have changed: {month.title()}.")
    return issues


def _protected_value_issues(original: str, candidate: str) -> list[str]:
    issues: list[str] = []
    source_numbers = _number_counts(original)
    candidate_numbers = _number_counts(candidate)
    if source_numbers != candidate_numbers:
        missing = source_numbers - candidate_numbers
        extra = candidate_numbers - source_numbers
        if missing:
            issues.append(
                "Missing or changed numeric value(s): "
                + ", ".join(sorted(missing.elements()))
            )
        if extra:
            issues.append(
                "Unexpected numeric value(s): "
                + ", ".join(sorted(extra.elements()))
            )
    for currency in _CURRENCY_RE.findall(original):
        if currency.casefold() not in candidate.casefold():
            issues.append(f"Currency marker was changed or omitted: {currency}")
    for match in _CAPITALIZED_WORD_RE.finditer(original):
        value = match.group()
        if value.casefold() in _COMMON_CAPITALIZED_WORDS:
            continue
        prefix = original[: match.start()]
        if prefix and prefix[-1].isalnum() and prefix[-1].islower():
            continue
        if value.casefold() not in candidate.casefold():
            issues.append(f"Possible proper name was changed or omitted: {value}")
    literals = extract_critical_literals(original)
    for email in literals["emails"]:
        if email.casefold() not in candidate.casefold():
            issues.append(f"Email address was changed or omitted: {email}")
    for url in literals["urls"]:
        if url.casefold() not in candidate.casefold():
            issues.append(f"URL was changed or omitted: {url}")
    for identifier in literals["identifiers"]:
        if identifier.casefold() not in candidate.casefold():
            issues.append(f"Identifier was changed or omitted: {identifier}")
    for phone in literals["phones"]:
        source_digits = re.sub(r"\D", "", phone.translate(str.maketrans("०१२३४५६७८९", "0123456789")))
        target_digits = re.sub(r"\D", "", candidate.translate(str.maketrans("०१२३४५६७८९", "0123456789")))
        if source_digits not in target_digits:
            issues.append(f"Telephone number was changed or omitted: {phone}")
    issues.extend(_date_issues(original, candidate))
    return issues


def _parse_batch_output(raw: str, expected_ids: set[str]) -> dict[str, dict]:
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise VerificationError(
            "invalid_response", "Gemini returned invalid JSON."
        ) from exc
    results = parsed.get("results") if isinstance(parsed, dict) else None
    if not isinstance(results, list):
        raise VerificationError(
            "invalid_response", "Gemini JSON did not contain a results array."
        )

    by_id: dict[str, dict] = {}
    for item in results:
        if not isinstance(item, dict):
            raise VerificationError(
                "invalid_response", "Gemini returned a malformed result item."
            )
        element_id = item.get("element_id")
        verdict = item.get("verdict")
        translation = item.get("translation")
        issues = item.get("issues")
        confidence = item.get("confidence")
        if (
            not isinstance(element_id, str)
            or verdict not in {"approved", "corrected", "uncertain"}
            or not isinstance(translation, str)
            or not isinstance(issues, list)
            or any(not isinstance(issue, str) for issue in issues)
            or not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0 <= confidence <= 1
            or not isinstance(item.get("correction_reason"), str)
            or not isinstance(item.get("legal_risk"), bool)
        ):
            raise VerificationError(
                "invalid_response", "Gemini returned invalid structured fields."
            )
        if element_id not in expected_ids or element_id in by_id:
            raise VerificationError(
                "invalid_response", "Gemini returned missing, duplicate, or unknown element IDs."
            )
        by_id[element_id] = {
            "verdict": verdict,
            "translation": translation.strip(),
            "issues": issues,
            "confidence": float(confidence),
            "correction_reason": item["correction_reason"].strip() or None,
            "legal_risk": item["legal_risk"],
        }
    if set(by_id) != expected_ids:
        raise VerificationError(
            "invalid_response", "Gemini omitted one or more requested elements."
        )
    return by_id


def _provider_accepts_direction(provider) -> bool:
    """Backward-compatible check for third-party verifier implementations."""
    try:
        parameters = inspect.signature(provider.verify_batch).parameters
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return False
    return "direction" in parameters


def _section_label(elements, element) -> str | None:
    """Best-effort section heading for verifier context (may be None)."""
    try:
        index = elements.index(element)
    except ValueError:
        return None
    size = float(getattr(getattr(element, "font", None), "size", 0) or 0)
    for candidate in reversed(elements[:index]):
        content = (getattr(candidate, "content", "") or "").strip()
        if not content or len(content) > 120:
            continue
        candidate_size = float(
            getattr(getattr(candidate, "font", None), "size", 0) or 0
        )
        is_heading = any(
            "heading" in note.casefold()
            for note in getattr(candidate, "notes", []) or []
        )
        if is_heading or (size and candidate_size >= size * 1.15):
            return content
    return None


class GeminiVerificationProvider:
    """Google Gemini Developer API client using the configured exact model."""

    name = "gemini"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model_id = settings.verification_model or "gemini-3.8-flash"

    def status(self) -> dict:
        return {
            "provider": self.name,
            "model": self.model_id,
            "loaded": False,
            "configured": bool(self.settings.verification_api_key),
            "detail": (
                "Gemini API key is configured; model availability is checked "
                "only when a verification request is made."
                if self.settings.verification_api_key
                else "Set KACHUWA_VERIFICATION_API_KEY in the backend environment."
            ),
        }

    def verify_batch(
        self,
        items: list[dict],
        context: str,
        terminology: list[str],
        direction: str = "en_to_ne",
    ) -> dict[str, dict]:
        api_key = self.settings.verification_api_key
        if not api_key:
            raise VerificationError(
                "not_configured",
                "Gemini verification is enabled but its backend API key is missing.",
            )
        system_instruction = (
            _SYSTEM_INSTRUCTION_NE_EN
            if (direction or "").strip().lower() == "ne_to_en"
            else _SYSTEM_INSTRUCTION_EN_NE
        )
        request_payload = {
            "systemInstruction": {
                "parts": [{"text": system_instruction}]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "context": context,
                                    "terminology": terminology,
                                    "elements": items,
                                },
                                ensure_ascii=False,
                            )
                        }
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": self.settings.verification_max_new_tokens,
                "responseMimeType": "application/json",
                "responseSchema": _RESPONSE_SCHEMA,
            },
        }
        url = f"{_API_ROOT}/{urllib.parse.quote(self.model_id, safe='')}:generateContent"
        request = urllib.request.Request(
            url,
            data=json.dumps(request_payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.settings.verification_timeout_seconds
            ) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                error_body = json.loads(exc.read().decode("utf-8"))
                detail = str(error_body.get("error", {}).get("message", ""))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
                pass
            if exc.code == 429:
                code = (
                    "quota_exhausted"
                    if re.search(r"quota|per.day|daily limit", detail, re.IGNORECASE)
                    else "rate_limited"
                )
                message = (
                    "Gemini free-tier quota is exhausted."
                    if code == "quota_exhausted"
                    else "Gemini rate limit reached; verification was deferred."
                )
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if retry_after:
                    message += f" Retry after {retry_after} seconds."
                raise VerificationError(code, message) from exc
            if exc.code == 404:
                raise VerificationError(
                    "model_unavailable",
                    f"Gemini model '{self.model_id}' is unavailable to this API key; "
                    "no alternative model was selected.",
                ) from exc
            if exc.code in {401, 403}:
                raise VerificationError(
                    "authentication_error",
                    "Gemini rejected the backend API key or project permissions.",
                ) from exc
            if exc.code >= 500:
                raise VerificationError(
                    "service_unavailable", "Gemini is temporarily unavailable."
                ) from exc
            raise VerificationError(
                "api_error",
                f"Gemini returned HTTP {exc.code}: {detail or 'request rejected'}.",
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise VerificationError(
                "network_error", f"Gemini network request failed: {type(exc).__name__}."
            ) from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise VerificationError(
                "invalid_response", "Gemini returned a non-JSON API response."
            ) from exc

        candidates = body.get("candidates") if isinstance(body, dict) else None
        if not isinstance(candidates, list) or not candidates:
            raise VerificationError(
                "invalid_response", "Gemini returned no response candidate."
            )
        parts = candidates[0].get("content", {}).get("parts", [])
        raw = "".join(
            part.get("text", "")
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
        return _parse_batch_output(raw, {item["element_id"] for item in items})


class VerificationService:
    """Batches requests, caches valid results, and gates risky corrections."""

    def __init__(
        self,
        settings: Settings | None = None,
        provider: VerificationProvider | None = None,
    ):
        self.settings = settings or get_settings()
        self.provider = provider
        if self.provider is None and self.settings.verification_provider == "gemini":
            self.provider = GeminiVerificationProvider(self.settings)
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._cache_lock = threading.Lock()

    def status(self) -> dict:
        if not self.settings.verification_enabled:
            return {
                "enabled": False,
                "provider": "disabled",
                "model": None,
                "loaded": False,
                "configured": False,
                "detail": "Verification is disabled.",
            }
        if self.provider is None:
            return {
                "enabled": True,
                "provider": self.settings.verification_provider,
                "model": self.settings.verification_model or None,
                "loaded": False,
                "configured": False,
                "detail": "Unsupported verification provider; no request was made.",
            }
        return {"enabled": True, **self.provider.status()}

    def _cache_key(
        self, element: dict, context: str, terminology: list[str]
    ) -> str:
        key_data = json.dumps(
            [
                self.provider.model_id if self.provider else "",
                element["original_text"],
                element["initial_translation"],
                element.get("document_title"),
                element.get("section"),
                element.get("page_number"),
                element.get("terminology", []),
                element.get("context_tags", []),
                context,
                terminology,
                "verification-v3",
            ],
            ensure_ascii=False,
        )
        return hashlib.sha256(key_data.encode("utf-8")).hexdigest()

    def _get_cached(self, key: str) -> dict | None:
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return dict(cached)
        return None

    def _set_cached(self, key: str, value: dict) -> None:
        with self._cache_lock:
            self._cache[key] = dict(value)
            self._cache.move_to_end(key)
            while len(self._cache) > _CACHE_SIZE:
                self._cache.popitem(last=False)

    def _make_result(
        self,
        element,
        initial: str,
        answer: dict | None = None,
        error: VerificationError | None = None,
        direction: str = "en_to_ne",
    ) -> VerificationResult:
        if error is not None:
            return VerificationResult(
                element_id=element.id,
                original_text=element.content,
                initial_translation=initial,
                verified_translation=initial,
                status="failed",
                issues=[str(error)],
                failure_code=error.code,
            )

        answer = answer or {}
        candidate = answer["translation"]
        findings = [issue.strip() for issue in answer["issues"] if issue.strip()]
        protected_issues = _protected_value_issues(element.content, candidate)
        issues = list(dict.fromkeys([*findings, *protected_issues]))
        confidence = answer["confidence"]
        is_ne_to_en = (direction or "").strip().lower() == "ne_to_en"
        legal_pattern = _LEGAL_RE_NE if is_ne_to_en else _LEGAL_RE
        legal_context = bool(legal_pattern.search(element.content or ""))
        legal_risk = legal_context or answer["legal_risk"]
        verdict = answer["verdict"]
        reason = answer["correction_reason"]
        if is_ne_to_en:
            target_present = bool(_LATIN_RE.search(candidate))
            target_missing = "Gemini proposal contains no English text."
            residual_source = bool(_DEVANAGARI_RE.search(candidate))
            residual_note = "Gemini proposal still contains untranslated Devanagari."
        else:
            target_present = bool(_DEVANAGARI_RE.search(candidate))
            target_missing = "Gemini proposal contains no Devanagari text."
            residual_source = False
            residual_note = ""
        uncertain = (
            verdict == "uncertain"
            or confidence < self.settings.verification_min_confidence
            or legal_risk
            or bool(protected_issues)
            or not candidate
            or not target_present
            or residual_source
        )
        if not candidate:
            issues.append("Gemini proposed an empty translation.")
        if not target_present:
            issues.append(target_missing)
        if residual_source:
            issues.append(residual_note)
        if legal_risk:
            issues.append("Legal language requires human review.")
        if confidence < self.settings.verification_min_confidence:
            issues.append(
                "Confidence is below the configured automatic-correction threshold."
            )

        if uncertain:
            status = "needs_review"
            verified = initial
            proposed = candidate or None
        elif verdict == "corrected" and candidate != initial:
            status = "corrected"
            verified = candidate
            proposed = None
            element.translated_text = candidate
        elif verdict == "approved" and candidate == initial:
            status = "passed"
            verified = initial
            proposed = None
        else:
            status = "needs_review"
            verified = initial
            proposed = candidate or None
            issues.append("Gemini verdict and proposed translation did not agree.")
        return VerificationResult(
            element_id=element.id,
            original_text=element.content,
            initial_translation=initial,
            verified_translation=verified,
            proposed_translation=proposed,
            status=status,
            issues=list(dict.fromkeys(issues)),
            confidence=confidence,
            correction_reason=reason,
        )

    def verify_layout(
        self,
        layout,
        *,
        release_primary=None,
        context_limit: int = 3000,
    ) -> dict:
        if not self.settings.verification_enabled:
            return self._summary("disabled", None, [])
        direction = getattr(layout, "direction", None) or "en_to_ne"
        if self.provider is None:
            items = []
            for page in layout.pages:
                for element in page.elements:
                    if (
                        element.translation_status != "success"
                        or not (element.translated_text or "").strip()
                    ):
                        continue
                    initial = element.initial_translation or element.translated_text
                    element.initial_translation = initial
                    result = VerificationResult(
                        element_id=element.id,
                        original_text=element.content,
                        initial_translation=initial,
                        verified_translation=initial,
                        status="failed",
                        issues=["Unsupported verification provider; no request was made."],
                        failure_code="unsupported_provider",
                    )
                    element.verification = result.as_dict()
                    items.append(result.as_dict())
            summary = self._summary("unsupported_provider", None, items)
            summary["total"] = len(items)
            summary["failed"] = len(items)
            summary["warnings"] = [
                "Unsupported verification provider; the initial translations were retained."
            ] if items else []
            return summary
        configured = bool(self.provider.status().get("configured"))
        if (
            configured
            and release_primary
            and self.settings.verification_unload_primary
        ):
            release_primary()

        items: list[dict] = []
        warnings: list[str] = []
        counts = {"passed": 0, "corrected": 0, "needs_review": 0, "failed": 0}
        failure_codes: list[str] = []
        total = 0
        batch_size = min(8, max(1, self.settings.verification_batch_size))
        terminology = list(layout.metadata.get("terminology", []))
        document_title = (
            str(getattr(layout, "filename", "") or "").strip() or None
        )
        provider_failure: VerificationError | None = None

        for page in layout.pages:
            eligible = [
                element
                for element in page.elements
                if element.translation_status == "success"
                and (element.content or "").strip()
                and (element.translated_text or "").strip()
            ]
            context = "\n".join(
                element.content for element in page.elements if element.content.strip()
            )[:context_limit]
            page_contexts = infer_contexts(context)
            for start in range(0, len(eligible), batch_size):
                batch = eligible[start : start + batch_size]
                initial_by_id: dict[str, str] = {}
                request_by_id: dict[str, dict] = {}
                key_by_id: dict[str, str] = {}
                for element in batch:
                    initial = element.initial_translation or element.translated_text or ""
                    element.initial_translation = initial
                    initial_by_id[element.id] = initial
                    element_contexts = page_contexts | infer_contexts(element.content)
                    request_item = {
                        "element_id": element.id,
                        "original_text": element.content,
                        "initial_translation": initial,
                        "document_title": document_title,
                        "section": _section_label(page.elements, element),
                        "page_number": getattr(element, "page_number", None),
                        "context_tags": sorted(element_contexts),
                        "terminology": terminology_prompt(
                            element.content, element_contexts, direction
                        ),
                        "preflight_issues": _protected_value_issues(
                            element.content, initial
                        ),
                    }
                    key = self._cache_key(request_item, context, terminology)
                    key_by_id[element.id] = key
                    request_by_id[element.id] = request_item

                answers: dict[str, dict] = {}
                missing: list[dict] = []
                for element in batch:
                    cached = self._get_cached(key_by_id[element.id])
                    if cached is None:
                        missing.append(request_by_id[element.id])
                    else:
                        answers[element.id] = cached
                error = provider_failure
                if missing and not configured:
                    error = VerificationError(
                        "not_configured",
                        "Gemini verification is enabled but its backend API key is missing.",
                    )
                    provider_failure = error
                elif missing:
                    if error is None:
                        try:
                            batch_terminology = list(
                                dict.fromkeys(
                                    [
                                        *terminology,
                                        *(
                                            term
                                            for item in missing
                                            for term in item.get("terminology", [])
                                        ),
                                    ]
                                )
                            )
                            if _provider_accepts_direction(self.provider):
                                batch_answers = self.provider.verify_batch(
                                    missing,
                                    context,
                                    batch_terminology,
                                    direction=direction,
                                )
                            else:
                                batch_answers = self.provider.verify_batch(
                                    missing,
                                    context,
                                    batch_terminology,
                                )
                            for item in missing:
                                answer = batch_answers[item["element_id"]]
                                answers[item["element_id"]] = answer
                                self._set_cached(key_by_id[item["element_id"]], answer)
                        except VerificationError as exc:
                            error = exc
                            provider_failure = exc
                        except Exception:
                            logger.exception("Unexpected Gemini verification failure")
                            error = VerificationError(
                                "provider_error",
                                "Gemini verification failed unexpectedly.",
                            )
                            provider_failure = error

                for element in batch:
                    total += 1
                    try:
                        result = self._make_result(
                            element,
                            initial_by_id[element.id],
                            answers.get(element.id),
                            error if element.id not in answers else None,
                            direction=direction,
                        )
                    except (KeyError, TypeError, ValueError):
                        result = VerificationResult(
                            element_id=element.id,
                            original_text=element.content,
                            initial_translation=initial_by_id[element.id],
                            verified_translation=initial_by_id[element.id],
                            status="failed",
                            issues=["Gemini returned an invalid structured result."],
                            failure_code="invalid_response",
                        )
                    element.verification = result.as_dict()
                    counts[result.status] += 1
                    if result.failure_code:
                        failure_codes.append(result.failure_code)
                    if result.issues:
                        warnings.append(
                            f"Element {element.id}: " + "; ".join(result.issues[:3])
                        )
                    items.append(result.as_dict())

        if total == 0:
            summary_status = "no_translations"
        elif counts["failed"] == total:
            summary_status = failure_codes[0] if failure_codes else "failed"
        elif counts["failed"] or counts["needs_review"]:
            summary_status = "needs_review"
        elif counts["corrected"]:
            summary_status = "corrected"
        else:
            summary_status = "passed"
        return {
            "status": summary_status,
            "provider": self.provider.name,
            "model": self.provider.model_id,
            "total": total,
            **counts,
            "items": items,
            "warnings": list(dict.fromkeys(warnings)),
        }

    def _summary(self, status: str, provider, items: list[dict]) -> dict:
        return {
            "status": status,
            "provider": provider.name if provider else "gemini",
            "model": provider.model_id if provider else self.settings.verification_model or None,
            "total": len(items),
            "passed": 0,
            "corrected": 0,
            "needs_review": 0,
            "failed": 0,
            "items": items,
            "warnings": [],
        }


_verification_lock = threading.Lock()
_verification_service: VerificationService | None = None


def get_verification_service() -> VerificationService:
    global _verification_service
    if _verification_service is None:
        with _verification_lock:
            if _verification_service is None:
                _verification_service = VerificationService()
    return _verification_service


def reset_verification_service() -> None:
    global _verification_service
    with _verification_lock:
        _verification_service = None
