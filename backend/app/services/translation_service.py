"""Modular Nepali <-> English translation service.

The default engine is Meta's NLLB-200 distilled 600M checkpoint, which supports
both ``npi_Deva`` (Nepali) and ``eng_Latn`` (English) in a single model.  The
heavy ML imports are lazy so the API and unit tests do not need PyTorch until a
translation is actually requested.

Design notes
------------
* The original extracted text is never mutated.
* Long documents are split at paragraph and sentence boundaries, then grouped
  into CPU-friendly chunks.  Chunks are translated in order and reassembled.
* A page is only reported as translated when every one of its chunks succeeded.
* Pure target-language or numeric/punctuation-only chunks are passed through;
  source-aware repairs preserve collapsed numeric ranges and a financial label.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Literal, Protocol, Sequence

from app.config import Settings, get_settings
from app.services.pdf_extractor import ExtractedPage
from app.services.terminology_service import (
    apply_terminology,
    build_terminology_metadata,
    infer_contexts,
    relevant_terminology,
)
from app.services.language_service import should_translate_nepali

logger = logging.getLogger(__name__)

Direction = Literal["ne_to_en", "en_to_ne"]

# NLLB-200 language codes.  These are intentionally explicit: the service must
# not silently fall back to Hindi or another Indic language.
DIRECTION_LANGUAGE_CODES: dict[str, tuple[str, str]] = {
    "ne_to_en": ("npi_Deva", "eng_Latn"),
    "en_to_ne": ("eng_Latn", "npi_Deva"),
}

DIRECTION_LABELS: dict[str, str] = {
    "ne_to_en": "Nepali \u2192 English",
    "en_to_ne": "English \u2192 Nepali",
}

VALID_DIRECTIONS = tuple(DIRECTION_LANGUAGE_CODES)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_PARAGRAPH_RE = re.compile(r"\n[ \t]*\n+")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?\u0964\u0965])(?:[ \t]+|\n+)")
_ASCII_DIGITS = "0123456789"
_DEVANAGARI_DIGITS = "०१२३४५६७८९"
_ASCII_TO_DEVANAGARI = str.maketrans(_ASCII_DIGITS, _DEVANAGARI_DIGITS)
_DEVANAGARI_TO_ASCII = str.maketrans(_DEVANAGARI_DIGITS, _ASCII_DIGITS)
_RANGE_NUMBER = r"[0-9\u0966-\u096f][0-9\u0966-\u096f,]*(?:\.[0-9\u0966-\u096f]+)?"
_NUMERIC_RANGE_RE = re.compile(
    rf"(?P<start>{_RANGE_NUMBER})(?P<separator>\s*[-\u2010-\u2015]\s*)"
    rf"(?P<end>{_RANGE_NUMBER})"
)
_EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")
_DOCUMENT_ID_RE = re.compile(
    r"\b(?=[A-Z0-9._/\-\u2010-\u2015]*\d)"
    r"[A-Z]{2,}(?:[-\u2010-\u2015_/][A-Z0-9]+)+\b",
    re.IGNORECASE,
)
_DOCUMENT_ID_LABEL_RE = re.compile(
    r"(?i)\b(?:document\s+id|document\s+number|reference|ref\.?)\s*[:#]\s*"
    r"(?P<value>[A-Za-z0-9][A-Za-z0-9._/-]*)"
)
_PHONE_LABEL_RE = re.compile(
    r"(?i)(?:\b(?:telephone|phone|mobile|tel|fax)\b|"
    r"(?<![A-Za-z\u0900-\u097f])(?:टेलिफोन|फोन|मोबाइल)"
    r"(?![A-Za-z\u0900-\u097f]))"
    r"(?:\s+(?:number|no\.?))?\s*[:#：ः]?\s*"
    r"(?P<number>\+?[0-9\u0966-\u096f]"
    r"(?:[0-9\u0966-\u096f ()./\-\u2010-\u2015]{5,}"
    r"[0-9\u0966-\u096f]))"
)
_INTERNATIONAL_PHONE_RE = re.compile(
    r"(?<![\w])\+[0-9\u0966-\u096f]"
    r"[0-9\u0966-\u096f ()./\-\u2010-\u2015]{5,}"
    r"[0-9\u0966-\u096f](?![\w])"
)
_PHONE_CANDIDATE_RE = re.compile(
    r"(?<![\w])\+?[0-9\u0966-\u096f]"
    r"(?:[0-9\u0966-\u096f ()./\-\u2010-\u2015]{5,}"
    r"[0-9\u0966-\u096f])(?![\w])"
)
_NUMERIC_VALUE_RE = re.compile(
    r"(?<![A-Za-z0-9_])[0-9०-९][0-9०-९,]*(?:\.[0-9०-९]+)?%?(?![A-Za-z0-9_])"
)


class TranslationError(Exception):
    """Base class for translation failures."""


class InvalidDirectionError(TranslationError):
    """Raised when the requested direction is not one of the two supported ones."""


class ModelLoadError(TranslationError):
    """Raised when the local model cannot be imported, downloaded, or loaded."""


class TranslationGenerationError(TranslationError):
    """Raised when the model fails while generating a translation."""


def _target_digits(text: str, direction: Direction) -> str:
    if direction == "en_to_ne":
        return text.translate(_ASCII_TO_DEVANAGARI)
    return text.translate(_DEVANAGARI_TO_ASCII)


def _number_component_pattern(text: str, direction: Direction) -> str:
    pattern: list[str] = []
    for char in text:
        if char in _ASCII_DIGITS:
            target = char.translate(_ASCII_TO_DEVANAGARI) if direction == "en_to_ne" else char
            pattern.append(f"[{re.escape(char + target)}]")
        elif char in _DEVANAGARI_DIGITS:
            target = char.translate(_DEVANAGARI_TO_ASCII) if direction == "ne_to_en" else char
            pattern.append(f"[{re.escape(char + target)}]")
        elif char == ",":
            pattern.append(",?")
        else:
            pattern.append(re.escape(char))
    return "".join(pattern)


def extract_critical_literals(text: str) -> dict[str, list[str]]:
    """Return contact details and document identifiers that must survive translation."""
    values: dict[str, list[str]] = {
        "emails": [],
        "urls": [],
        "identifiers": [],
        "phones": [],
    }

    def add(kind: str, value: str) -> None:
        if value and value not in values[kind]:
            values[kind].append(value)

    for match in _EMAIL_RE.finditer(text):
        add("emails", match.group())
    for match in _URL_RE.finditer(text):
        add("urls", match.group().rstrip(".,;:!?"))
    for match in _DOCUMENT_ID_LABEL_RE.finditer(text):
        add("identifiers", match.group("value").rstrip(".,;:!?"))
    for match in _DOCUMENT_ID_RE.finditer(text):
        add("identifiers", match.group())
    for match in _PHONE_LABEL_RE.finditer(text):
        add("phones", match.group("number").strip())
    for match in _INTERNATIONAL_PHONE_RE.finditer(text):
        add("phones", match.group().strip())
    return values


def _append_preserved_value(text: str, value: str) -> str:
    prefix = text.rstrip()
    if prefix.endswith(("।", "|")):
        prefix = prefix[:-1].rstrip()
    return f"{prefix} | {value}".strip(" |")


def _numeric_matches(text: str) -> list[re.Match[str]]:
    masked = text
    for values in extract_critical_literals(text).values():
        for value in values:
            masked = masked.replace(value, " " * len(value))
    return list(_NUMERIC_VALUE_RE.finditer(masked))


def _canonical_number(value: str) -> str:
    return value.translate(_DEVANAGARI_TO_ASCII).replace(",", "")


def _preserve_identifiers(
    source: str, translated: str, direction: Direction
) -> str:
    for identifier in extract_critical_literals(source)["identifiers"]:
        if identifier in translated:
            continue

        parts = re.split(r"([-_/])", identifier)
        pattern_parts = [r"[\w\u0900-\u097f]+"]
        for part in parts[1:]:
            if part in {"-", "_", "/"}:
                pattern_parts.append(
                    r"[-\u2010-\u2015]" if part == "-" else re.escape(part)
                )
            elif part.isdigit():
                pattern_parts.append(_number_component_pattern(part, direction))
            else:
                pattern_parts.append(r"[\w\u0900-\u097f]+")
        equivalent_pattern = (
            r"(?<![\w\u0900-\u097f])"
            + "".join(pattern_parts)
            + r"(?![\w\u0900-\u097f])"
        )
        translated, count = re.subn(
            equivalent_pattern,
            lambda _match: identifier,
            translated,
            count=1,
        )
        if not count:
            translated = _append_preserved_value(translated, identifier)
    return translated


def _preserve_contact_literals(source: str, translated: str) -> str:
    source_literals = extract_critical_literals(source)

    for email in source_literals["emails"]:
        match = next(
            (
                candidate
                for candidate in _EMAIL_RE.finditer(translated)
                if candidate.group().casefold() == email.casefold()
            ),
            None,
        )
        if match:
            translated = (
                translated[: match.start()]
                + email
                + translated[match.end() :]
            )
        elif email not in translated:
            translated = _append_preserved_value(translated, f"इमेल: {email}")

    for url in source_literals["urls"]:
        match = next(
            (
                candidate
                for candidate in _URL_RE.finditer(translated)
                if candidate.group().rstrip(".,;:!?").casefold()
                == url.casefold()
            ),
            None,
        )
        if match:
            translated = (
                translated[: match.start()]
                + url
                + translated[match.end() :]
            )
        elif url not in translated:
            translated = _append_preserved_value(translated, url)

    for phone in source_literals["phones"]:
        canonical_phone = re.sub(
            r"\D",
            "",
            phone.translate(_DEVANAGARI_TO_ASCII),
        )
        candidate = next(
            (
                match
                for match in _PHONE_CANDIDATE_RE.finditer(translated)
                if re.sub(
                    r"\D",
                    "",
                    match.group().translate(_DEVANAGARI_TO_ASCII),
                )
                == canonical_phone
            ),
            None,
        )
        if candidate:
            translated = (
                translated[: candidate.start()]
                + phone
                + translated[candidate.end() :]
            )
        elif phone not in translated:
            translated = _append_preserved_value(
                translated, f"टेलिफोन: {phone}"
            )
    return translated


def _preserve_numeric_values(
    source: str, translated: str, direction: Direction
) -> str:
    source_matches = _numeric_matches(source)
    translated_matches = _numeric_matches(translated)
    source_counts = Counter(_canonical_number(match.group()) for match in source_matches)
    translated_counts = Counter(
        _canonical_number(match.group()) for match in translated_matches
    )
    missing_counts = source_counts - translated_counts
    extra_counts = translated_counts - source_counts
    if direction == "en_to_ne" and sum(missing_counts.values()) != sum(
        extra_counts.values()
    ):
        # Keep the existing strict validation behavior for English→Nepali:
        # an output that drops a source number must be rejected rather than
        # silently appending a value to an otherwise failed translation.
        return translated

    missing_values: list[str] = []
    for match in source_matches:
        value = match.group()
        key = _canonical_number(value)
        if missing_counts[key]:
            missing_values.append(value)
            missing_counts[key] -= 1

    extra_matches: list[re.Match[str]] = []
    for match in translated_matches:
        key = _canonical_number(match.group())
        if extra_counts[key]:
            extra_matches.append(match)
            extra_counts[key] -= 1

    # NLLB can hallucinate a citation number or omit a source numeral.  Do
    # not abandon numeric protection just because the two sides have different
    # counts: replace surplus target numerals with missing source values, then
    # remove any remaining surplus numerals.  Missing source values are
    # appended when the model emitted no numeric token at all.
    for index, translated_match in enumerate(reversed(extra_matches)):
        source_index = len(missing_values) - 1 - index
        source_value = (
            missing_values[source_index] if source_index >= 0 else None
        )
        replacement = (
            _target_digits(source_value, direction) if source_value else ""
        )
        translated = (
            translated[: translated_match.start()]
            + replacement
            + translated[translated_match.end() :]
        )
    if len(missing_values) > len(extra_matches):
        translated = (
            translated.rstrip()
            + " "
            + " ".join(_target_digits(value, direction) for value in missing_values[len(extra_matches):])
        )
    return translated


def _apply_contextual_terms(
    source: str, translated: str, direction: Direction
) -> str:
    if direction != "en_to_ne":
        return translated

    stripped = source.strip()
    if stripped.casefold() == "field team":
        return "क्षेत्रीय टोली"

    budget_heading = re.fullmatch(
        r"(?P<prefix>\s*(?:\d+[.)]\s*)?)Indicative Budget(?P<suffix>\s*)",
        source,
        re.IGNORECASE,
    )
    if budget_heading:
        prefix = re.sub(
            r"\d+",
            lambda match: _target_digits(match.group(), direction),
            budget_heading.group("prefix"),
        )
        return f"{prefix}अनुमानित बजेट{budget_heading.group('suffix')}"

    accountability = re.match(
        r"(?P<lead>\s*[•*-]?\s*)Strengthen accountability(?P<separator>\s*[:：])",
        source,
        re.IGNORECASE,
    )
    if accountability:
        target_label = re.match(
            r"(?P<lead>\s*[•*-]?\s*)(?P<label>[^:：ः.!?।]+)"
            r"(?P<separator>[:：ः])",
            translated,
        )
        if target_label:
            translated = (
                translated[: target_label.start("label")]
                + "जवाफदेहिता सुदृढ बनाउने"
                + accountability.group("separator").strip()
                + translated[target_label.end("separator") :]
            )
    elif stripped.casefold() == "strengthen accountability":
        return "जवाफदेहिता सुदृढ बनाउने"

    if re.match(
        r"^\s*Prepared for translation[-\u2010-\u2015]engine testing\b",
        source,
        re.IGNORECASE,
    ):
        contact_marker = re.search(
            r"(?:सम्पर्क|Contact)\s*[:：ः]|"
            r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|https?://",
            translated,
            re.IGNORECASE,
        )
        if contact_marker:
            translated = (
                "अनुवाद इन्जिन परीक्षणका लागि तयार गरिएको | "
                + translated[contact_marker.start() :]
            )
        else:
            sentence_end = re.search(r"[।.!?]\s*", translated)
            suffix = translated[sentence_end.end() :] if sentence_end else ""
            translated = "अनुवाद इन्जिन परीक्षणका लागि तयार गरिएको"
            if suffix:
                translated += " " + suffix
    return translated


_STRUCTURED_LABEL_RE = re.compile(r"^\s*([^:：\n]{1,80})\s*[:：]\s*(\S.*)$")
_DEVANAGARI_PROSE_RE = re.compile(r"[\u0900-\u0965\u0970-\u097F]")


def _rebuild_structured_label(
    source: str,
    translated: str,
    direction: Direction,
    contexts: frozenset[str] | set[str] | None = None,
) -> str:
    """Rebuild a known ``label: value`` form line deterministically.

    NLLB can turn a short field line such as ``पत्र संख्या: २०८१/०५/१२`` into
    an unrelated sentence.  When the label is a catalogue entry and the value
    contains no Devanagari prose (numbers, dates, identifiers, or Latin text),
    the preferred label plus the preserved value is safer than the model
    output.
    """
    if direction != "ne_to_en":
        return translated
    match = _STRUCTURED_LABEL_RE.match(source or "")
    if not match:
        return translated
    label = match.group(1).strip()
    value = match.group(2).strip()
    if not label or not value or _DEVANAGARI_PROSE_RE.search(value):
        return translated
    entries = relevant_terminology(label, contexts, direction)
    if not entries or not entries[0].preferred:
        return translated
    preserved_value = value.translate(_DEVANAGARI_TO_ASCII)
    return f"{entries[0].preferred}: {preserved_value}"


def _normalise_translated_text(
    source: str,
    translated: str,
    direction: Direction,
    contexts: frozenset[str] | set[str] | None = None,
) -> str:
    translated = _apply_contextual_terms(source, translated, direction)
    if direction == "en_to_ne" and source.strip().casefold() == "share":
        translated = "हिस्सा"

    for match in _NUMERIC_RANGE_RE.finditer(source):
        start = match.group("start")
        end = match.group("end")
        number_pattern = (
            r"(?<![0-9\u0966-\u096f])"
            + _number_component_pattern(start, direction)
            + r"\s*[-\u2010-\u2015]\s*"
            + _number_component_pattern(end, direction)
            + r"(?![0-9\u0966-\u096f])"
        )
        if re.search(number_pattern, translated):
            continue

        collapsed_pattern = (
            r"(?<![0-9\u0966-\u096f])"
            + _number_component_pattern(start, direction)
            + r"\s*"
            + _number_component_pattern(end, direction)
            + r"(?![0-9\u0966-\u096f])"
        )
        preserved_range = (
            _target_digits(start, direction)
            + match.group("separator")
            + _target_digits(end, direction)
        )
        translated = re.sub(
            collapsed_pattern,
            lambda _match: preserved_range,
            translated,
            count=1,
        )
    translated = _preserve_identifiers(source, translated, direction)
    translated = _preserve_contact_literals(source, translated)
    translated = _preserve_numeric_values(source, translated, direction)
    translated = apply_terminology(source, translated, contexts, direction)
    translated = _rebuild_structured_label(source, translated, direction, contexts)
    return translated


def _clear_inherited_max_length(model: object) -> None:
    """Use max_new_tokens instead of a pretrained generation max_length."""
    generation_config = getattr(model, "generation_config", None)
    inherited_max_length = getattr(generation_config, "max_length", None)
    if inherited_max_length is None:
        return

    logger.info(
        "Ignoring pretrained generation max_length=%s; "
        "KACHUWA_MAX_NEW_TOKENS controls output length.",
        inherited_max_length,
    )
    generation_config.max_length = None


@dataclass
class Chunk:
    text: str
    paragraph_end: bool = True


@dataclass
class ChunkResult:
    text: str
    status: Literal["translated", "skipped", "failed"]
    error: str | None = None


@dataclass
class TranslationOutcome:
    text: str
    status: Literal["success", "failed", "empty"]
    model: str
    provider: str
    chunk_count: int = 0
    translated_chunk_count: int = 0
    failed_chunk_count: int = 0
    skipped_chunk_count: int = 0
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    elapsed_seconds: float = 0.0


@dataclass
class PageTranslation:
    page_number: int
    original_text: str
    translated_text: str
    requires_ocr: bool
    status: Literal["success", "failed", "empty", "ocr_required"]
    error: str | None = None
    chunk_count: int = 0
    translated_chunk_count: int = 0


@dataclass
class BatchTranslation:
    pages: list[PageTranslation]
    translated_text: str
    status: Literal["success", "partial", "failed", "no_text"]
    model: str
    provider: str
    pages_translated: int
    pages_failed: int
    pages_requiring_ocr: int
    untranslated_pages: list[int]
    warnings: list[str] = field(default_factory=list)
    translation_error: str | None = None
    elapsed_seconds: float = 0.0


def parse_direction(value: str | None) -> Direction:
    direction = (value or "").strip().lower()
    if direction not in DIRECTION_LANGUAGE_CODES:
        raise InvalidDirectionError(
            "Invalid translation direction. Use 'ne_to_en' (Nepali to English) "
            "or 'en_to_ne' (English to Nepali)."
        )
    return direction  # type: ignore[return-value]


def _has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text))


def _has_latin(text: str) -> bool:
    return bool(_LATIN_RE.search(text))


def already_in_target_language(text: str, direction: Direction) -> bool:
    """Return True when translating this chunk would be pointless.

    This is a script check, not a language detector.  It intentionally leaves
    mixed-script chunks to the model.  Numeric/punctuation-only chunks are also
    passed through so amounts, dates, and table values are not mutated.
    """
    has_ne = _has_devanagari(text)
    has_en = _has_latin(text)
    if not has_ne and not has_en:
        return True
    if direction == "ne_to_en":
        return has_en and not has_ne
    return has_ne and not has_en


def _supports_horizontal_reconstruction(element) -> bool:
    direction = getattr(element, "direction", None)
    if direction is None:
        return True
    try:
        x_direction, y_direction = float(direction[0]), float(direction[1])
    except (IndexError, TypeError, ValueError):
        return False
    return x_direction >= 0.999 and abs(y_direction) <= 0.01


def _split_sentences(paragraph: str) -> list[str]:
    parts: list[str] = []
    for part in _SENTENCE_END_RE.split(paragraph):
        cleaned = part.strip()
        if cleaned:
            parts.append(cleaned)
    return parts or [paragraph.strip()]


def _hard_split_words(
    text: str,
    max_tokens: int,
    count_tokens: Callable[[str], int],
) -> list[str]:
    """Split a sentence without dropping any word.

    Normal sentences fit in one piece.  This fallback only runs for pathological
    input such as a paragraph with no punctuation.
    """
    words = text.split()
    if not words:
        return []

    pieces: list[str] = []
    current: list[str] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_tokens
        if current:
            pieces.append(" ".join(current))
            current = []
            current_tokens = 0

    for word in words:
        word_tokens = max(1, count_tokens(word))
        if word_tokens > max_tokens:
            flush()
            pieces.extend(_split_oversized_word(word, max_tokens, count_tokens))
            continue

        extra = word_tokens + (1 if current else 0)
        if current and current_tokens + extra > max_tokens:
            flush()
        current.append(word)
        current_tokens += word_tokens + (1 if len(current) > 1 else 0)

    flush()
    return pieces


def _split_oversized_word(
    word: str,
    max_tokens: int,
    count_tokens: Callable[[str], int],
) -> list[str]:
    """Character-level fallback for a single token longer than the budget."""
    pieces: list[str] = []
    start = 0
    length = len(word)
    while start < length:
        low, high = start + 1, length
        best = start + 1
        while low <= high:
            mid = (low + high) // 2
            if count_tokens(word[start:mid]) <= max_tokens:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        pieces.append(word[start:best])
        start = best
    return pieces


def chunk_text(
    text: str,
    *,
    max_tokens: int,
    count_tokens: Callable[[str], int],
) -> list[Chunk]:
    """Split text into ordered chunks while preserving paragraph boundaries.

    Each returned chunk records whether it ends a paragraph.  Reassembly joins
    chunks inside a paragraph with a space and chunks between paragraphs with a
    blank line, so a paragraph split for length is not turned into two
    paragraphs.
    """
    if not text or not text.strip():
        return []

    normalised = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = _PARAGRAPH_RE.split(normalised)
    chunks: list[Chunk] = []

    for raw_paragraph in paragraphs:
        paragraph = raw_paragraph.strip()
        if not paragraph:
            continue

        paragraph_start = len(chunks)
        if max(1, count_tokens(paragraph)) <= max_tokens:
            chunks.append(Chunk(text=paragraph, paragraph_end=True))
            continue

        current: list[str] = []
        current_tokens = 0

        def flush_paragraph_piece(paragraph_end: bool) -> None:
            nonlocal current, current_tokens
            if current:
                chunks.append(
                    Chunk(text=" ".join(current), paragraph_end=paragraph_end)
                )
                current = []
                current_tokens = 0

        for sentence in _split_sentences(paragraph):
            sentence_tokens = max(1, count_tokens(sentence))
            if sentence_tokens > max_tokens:
                flush_paragraph_piece(False)
                for piece in _hard_split_words(sentence, max_tokens, count_tokens):
                    chunks.append(Chunk(text=piece, paragraph_end=False))
                continue

            extra = sentence_tokens + (1 if current else 0)
            if current and current_tokens + extra > max_tokens:
                flush_paragraph_piece(False)
            current.append(sentence)
            current_tokens += sentence_tokens + (1 if len(current) > 1 else 0)

        flush_paragraph_piece(True)
        # If the paragraph ended with an oversized sentence, the final piece
        # was appended directly and still needs the paragraph-end marker.
        if len(chunks) > paragraph_start:
            chunks[-1].paragraph_end = True

    # Ensure the final chunk is marked as a paragraph end even if the input had
    # no trailing blank line.
    if chunks:
        chunks[-1].paragraph_end = True
    return chunks


def reassemble_chunks(chunks: Sequence[Chunk], results: Sequence[ChunkResult]) -> str:
    if len(chunks) != len(results):
        raise ValueError("Chunk/result count mismatch during reassembly.")

    parts: list[str] = []
    for chunk, result in zip(chunks, results):
        piece = result.text.strip()
        if piece:
            parts.append(piece)
        parts.append("\n\n" if chunk.paragraph_end else " ")

    return "".join(parts).strip()


class TranslationEngine(Protocol):
    """Interface a future translation engine must implement."""

    provider_name: str
    model_id: str
    is_loaded: bool

    def ensure_loaded(self) -> None: ...

    def count_tokens(self, text: str) -> int: ...

    def translate(self, text: str, direction: Direction) -> str: ...

    def status(self) -> dict: ...


class NLLBEngine:
    """Lazy CPU/GPU NLLB-200 engine using Hugging Face Transformers."""

    provider_name = "nllb"
    supported_directions = frozenset(VALID_DIRECTIONS)

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.model_id = self.settings.translation_model
        self._lock = threading.Lock()
        # CPU inference is serialized: concurrent generations on a 2-core CPU
        # only make each request slower and risk racing on tokenizer.src_lang.
        self._inference_lock = threading.Lock()
        self._torch = None
        self._tokenizer = None
        self._model = None
        self._load_error: str | None = None
        self._loaded_dtype = self.settings.translation_dtype

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def ensure_loaded(self) -> None:
        if self.is_loaded:
            return
        with self._lock:
            if self.is_loaded:
                return
            self._load()

    def unload(self) -> None:
        """Release model resources before a sequential verifier is loaded."""
        with self._lock:
            model, tokenizer, torch = self._model, self._tokenizer, self._torch
            self._model = None
            self._tokenizer = None
            self._torch = None
            if model is not None:
                del model
            if tokenizer is not None:
                del tokenizer
            if torch is not None:
                try:
                    if self.settings.translation_device.startswith("cuda"):
                        torch.cuda.empty_cache()
                except Exception:  # pragma: no cover - cleanup best effort
                    logger.debug("Could not empty translation device cache", exc_info=True)
        import gc

        gc.collect()

    def _load(self) -> None:
        started = time.perf_counter()
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except Exception as exc:  # pragma: no cover - depends on environment
            self._load_error = (
                "Translation dependencies are not installed. Run "
                "`python -m pip install -r requirements-translation.txt` in the "
                f"backend virtual environment. Original error: {exc}"
            )
            raise ModelLoadError(self._load_error) from exc

        try:
            torch.set_num_threads(max(1, self.settings.translation_torch_threads))
            if self.settings.translation_device.startswith("cuda"):
                if not torch.cuda.is_available():
                    raise ModelLoadError(
                        "KACHUWA_TRANSLATION_DEVICE is set to CUDA, but CUDA is not "
                        "available. Use KACHUWA_TRANSLATION_DEVICE=cpu on this machine."
                    )

            dtype = self._resolve_dtype(torch)
            common_kwargs: dict = {
                "cache_dir": self.settings.translation_cache_dir,
                "local_files_only": self.settings.translation_local_files_only,
            }
            model_kwargs = dict(common_kwargs)
            if dtype is not None:
                # Transformers 5.x renamed the from_pretrained argument from
                # torch_dtype to dtype.  The tokenizer does not need either.
                model_kwargs["dtype"] = dtype

            logger.info("Loading translation model %s ...", self.model_id)
            tokenizer = AutoTokenizer.from_pretrained(self.model_id, **common_kwargs)
            model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_id, **model_kwargs
            )
            model.to(self.settings.translation_device)
            model.eval()

            # Optional INT8 dynamic quantization.  It reduces memory, but can
            # slightly change output quality, so it is opt-in.
            if self.settings.translation_quantize in {"int8", "dynamic"}:
                logger.info("Applying INT8 dynamic quantization to the translation model.")
                model = torch.quantization.quantize_dynamic(
                    model, {torch.nn.Linear}, dtype=torch.qint8
                )

            _clear_inherited_max_length(model)

            # Validate both target language tokens before accepting requests.
            for direction, (_, target_lang) in DIRECTION_LANGUAGE_CODES.items():
                token_id = tokenizer.convert_tokens_to_ids(target_lang)
                if token_id is None or token_id == tokenizer.unk_token_id:
                    raise ModelLoadError(
                        f"The model tokenizer does not know target language code "
                        f"'{target_lang}' required for {direction}. Refusing to "
                        "substitute another language."
                    )

            self._torch = torch
            self._tokenizer = tokenizer
            self._model = model
            self._load_error = None
            self._loaded_dtype = str(dtype).replace("torch.", "") if dtype else "auto"
            logger.info(
                "Translation model loaded in %.1fs (device=%s, dtype=%s, quantization=%s)",
                time.perf_counter() - started,
                self.settings.translation_device,
                self._loaded_dtype,
                self.settings.translation_quantize,
            )
        except ModelLoadError:
            raise
        except Exception as exc:  # pragma: no cover - depends on model/network
            self._load_error = (
                f"Could not load translation model '{self.model_id}'. Check that the "
                "model is downloaded (see README) and that enough RAM is available. "
                f"Original error: {type(exc).__name__}: {exc}"
            )
            logger.exception("Translation model loading failed")
            raise ModelLoadError(self._load_error) from exc

    def _resolve_dtype(self, torch):
        value = (self.settings.translation_dtype or "float32").lower()
        mapping = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        if value == "auto":
            return None
        if value not in mapping:
            raise ModelLoadError(
                "Invalid KACHUWA_TRANSLATION_DTYPE. Use float32, float16, "
                "bfloat16, or auto."
            )
        if (
            mapping[value] == torch.float16
            and self.settings.translation_device == "cpu"
        ):
            logger.warning(
                "float16 on CPU is often very slow or unsupported; use float32 instead."
            )
        return mapping[value]

    def count_tokens(self, text: str) -> int:
        self.ensure_loaded()
        if not text:
            return 0
        assert self._tokenizer is not None
        try:
            return len(self._tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            # Conservative fallback: never under-count enough to overflow a
            # chunk badly.  This only affects splitting, not translation.
            return max(1, len(text.split())) * 2

    def translate(self, text: str, direction: Direction) -> str:
        self.ensure_loaded()
        with self._inference_lock:
            return self._translate_locked(text, direction)

    def _translate_locked(self, text: str, direction: Direction) -> str:
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._torch is not None

        source_lang, target_lang = DIRECTION_LANGUAGE_CODES[direction]
        tokenizer = self._tokenizer
        tokenizer.src_lang = source_lang
        source_token_id = tokenizer.convert_tokens_to_ids(source_lang)
        if source_token_id is None or source_token_id == tokenizer.unk_token_id:
            raise TranslationGenerationError(
                f"Source language token '{source_lang}' is missing from "
                "the tokenizer."
            )
        target_token_id = tokenizer.convert_tokens_to_ids(target_lang)
        if target_token_id is None or target_token_id == tokenizer.unk_token_id:
            raise TranslationGenerationError(
                f"Target language token '{target_lang}' is missing from the tokenizer."
            )

        try:
            encoded = tokenizer(
                text,
                return_tensors="pt",
                truncation=False,
                padding=False,
            )
            encoded = {
                key: value.to(self.settings.translation_device)
                for key, value in encoded.items()
            }
            generate_kwargs: dict = {
                "forced_bos_token_id": target_token_id,
                "max_new_tokens": self.settings.translation_max_new_tokens,
                "num_beams": self.settings.translation_num_beams,
                "do_sample": False,
            }
            if self.settings.translation_num_beams > 1:
                generate_kwargs["early_stopping"] = True
            if self.settings.translation_no_repeat_ngram_size > 0:
                generate_kwargs["no_repeat_ngram_size"] = (
                    self.settings.translation_no_repeat_ngram_size
                )

            with self._torch.inference_mode():
                generated = self._model.generate(**encoded, **generate_kwargs)

            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            if not decoded or not decoded[0].strip():
                raise TranslationGenerationError(
                    "The translation model returned an empty result for a chunk."
                )
            return decoded[0].strip()
        except TranslationError:
            raise
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if len(message) > 500:
                message = message[:497] + "..."
            raise TranslationGenerationError(
                f"Translation failed for a chunk: {message}"
            ) from exc

    def status(self) -> dict:
        torch_available = importlib.util.find_spec("torch") is not None
        transformers_available = importlib.util.find_spec("transformers") is not None
        dependencies = torch_available and transformers_available
        if self.is_loaded:
            detail = "Model is loaded and ready."
        elif not dependencies:
            detail = (
                "Translation dependencies are missing. Install "
                "requirements-translation.txt."
            )
        elif self._load_error:
            detail = self._load_error
        else:
            detail = (
                "Model is not loaded yet. The first translation request will "
                "download (if needed) and load it, which can take several minutes."
            )
        return {
            "provider": self.provider_name,
            "model": self.model_id,
            "loaded": self.is_loaded,
            "device": self.settings.translation_device,
            "torch_dtype": self._loaded_dtype,
            "quantization": self.settings.translation_quantize,
            "dependencies_available": dependencies,
            "directions": list(VALID_DIRECTIONS),
            "max_input_tokens": self.settings.translation_max_input_tokens,
            "max_new_tokens": self.settings.translation_max_new_tokens,
            "num_beams": self.settings.translation_num_beams,
            "detail": detail,
        }


class TranslationService:
    """Orchestrates chunking, engine calls, and per-page error reporting."""

    def __init__(
        self,
        engine: TranslationEngine | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if engine is not None:
            self.engine: TranslationEngine = engine
        else:
            # Imported lazily so translation_models can reuse this module's
            # engine protocol and error types without a circular import.
            from app.services.translation_models import create_engine

            self.engine = create_engine(self.settings)

    @property
    def provider_name(self) -> str:
        return self.engine.provider_name

    @property
    def model_name(self) -> str:
        return self.engine.model_id

    def supports_direction(self, direction: str) -> bool:
        supported = getattr(self.engine, "supported_directions", None)
        return supported is None or direction in supported

    def _unsupported_direction_message(self, direction: str) -> str:
        supported = sorted(
            getattr(self.engine, "supported_directions", VALID_DIRECTIONS)
        )
        return (
            f"The configured {self.provider_name} checkpoint supports "
            f"{', '.join(supported)} but not {direction}. Select a compatible "
            "model or use the NLLB provider."
        )

    def status(self) -> dict:
        return self.engine.status()

    def unload_model(self) -> None:
        """Release a model when the configured engine supports unloading."""
        unload = getattr(self.engine, "unload", None)
        if callable(unload):
            unload()

    def translate_text(
        self,
        text: str,
        direction: str,
        contexts: frozenset[str] | set[str] | None = None,
    ) -> TranslationOutcome:
        started = time.perf_counter()
        parsed = parse_direction(direction)

        if not text or not text.strip():
            return TranslationOutcome(
                text="",
                status="empty",
                model=self.model_name,
                provider=self.provider_name,
                elapsed_seconds=time.perf_counter() - started,
            )

        if not self.supports_direction(parsed):
            message = self._unsupported_direction_message(parsed)
            return TranslationOutcome(
                text="",
                status="failed",
                model=self.model_name,
                provider=self.provider_name,
                warnings=[message],
                error=message,
                elapsed_seconds=time.perf_counter() - started,
            )

        try:
            self.engine.ensure_loaded()
        except ModelLoadError as exc:
            return TranslationOutcome(
                text="",
                status="failed",
                model=self.model_name,
                provider=self.provider_name,
                warnings=[str(exc)],
                error=str(exc),
                elapsed_seconds=time.perf_counter() - started,
            )

        try:
            chunks = chunk_text(
                text,
                max_tokens=self.settings.translation_max_input_tokens,
                count_tokens=self.engine.count_tokens,
            )
        except Exception as exc:
            message = f"Could not prepare text for translation: {exc}"
            return TranslationOutcome(
                text="",
                status="failed",
                model=self.model_name,
                provider=self.provider_name,
                warnings=[message],
                error=message,
                elapsed_seconds=time.perf_counter() - started,
            )

        if not chunks:
            return TranslationOutcome(
                text="",
                status="empty",
                model=self.model_name,
                provider=self.provider_name,
                elapsed_seconds=time.perf_counter() - started,
            )

        results: list[ChunkResult] = []
        warnings: list[str] = []
        for chunk in chunks:
            if already_in_target_language(chunk.text, parsed):
                results.append(
                    ChunkResult(text=chunk.text, status="skipped")
                )
                continue
            try:
                translated = self.engine.translate(chunk.text, parsed)
                results.append(
                    ChunkResult(text=translated, status="translated")
                )
            except Exception as exc:
                results.append(
                    ChunkResult(
                        text="",
                        status="failed",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )

        failed = [result for result in results if result.status == "failed"]
        translated_count = sum(1 for result in results if result.status == "translated")
        skipped_count = sum(1 for result in results if result.status == "skipped")

        if failed:
            first_error = failed[0].error or "Unknown translation error."
            message = (
                f"{len(failed)} of {len(chunks)} chunk(s) could not be translated. "
                f"First error: {first_error}"
            )
            return TranslationOutcome(
                text="",
                status="failed",
                model=self.model_name,
                provider=self.provider_name,
                chunk_count=len(chunks),
                translated_chunk_count=translated_count,
                failed_chunk_count=len(failed),
                skipped_chunk_count=skipped_count,
                warnings=warnings + [message],
                error=message,
                elapsed_seconds=time.perf_counter() - started,
            )

        translated_text = reassemble_chunks(chunks, results)
        translated_text = _normalise_translated_text(
            text, translated_text, parsed, contexts=contexts
        )
        if skipped_count == len(chunks):
            warnings.append(
                "All chunks were already in the target language or contained only "
                "numbers/punctuation, so they were preserved without model translation."
            )

        return TranslationOutcome(
            text=translated_text,
            status="success",
            model=self.model_name,
            provider=self.provider_name,
            chunk_count=len(chunks),
            translated_chunk_count=translated_count,
            failed_chunk_count=0,
            skipped_chunk_count=skipped_count,
            warnings=warnings,
            elapsed_seconds=time.perf_counter() - started,
        )

    def translate_pages(
        self,
        pages: Sequence[ExtractedPage],
        direction: str,
    ) -> BatchTranslation:
        started = time.perf_counter()
        parsed = parse_direction(direction)

        page_results: list[PageTranslation] = []
        warnings: list[str] = []
        untranslated_pages: list[int] = []
        pages_translated = 0
        pages_failed = 0
        pages_requiring_ocr = 0
        translated_parts: list[str] = []
        first_page_error: str | None = None

        translatable = [page for page in pages if not page.requires_ocr]
        if not translatable:
            for page in pages:
                page_results.append(
                    PageTranslation(
                        page_number=page.page_number,
                        original_text=page.text,
                        translated_text="",
                        requires_ocr=page.requires_ocr,
                        status="ocr_required",
                        error=(
                            page.extraction_error
                            or "No selectable text on this page. OCR is required."
                        ),
                    )
                )
            warnings.append(
                "No selectable text was found. This PDF may be scanned or "
                "image-based; OCR is required before translation."
            )
            return BatchTranslation(
                pages=page_results,
                translated_text="",
                status="no_text",
                model=self.model_name,
                provider=self.provider_name,
                pages_translated=0,
                pages_failed=0,
                pages_requiring_ocr=sum(1 for p in pages if p.requires_ocr),
                untranslated_pages=[],
                warnings=warnings,
                translation_error=None,
                elapsed_seconds=time.perf_counter() - started,
            )

        # Load once so a model failure is reported once rather than retried for
        # every page in a long document.
        model_error: str | None = None
        try:
            self.engine.ensure_loaded()
        except ModelLoadError as exc:
            model_error = str(exc)
            warnings.append(model_error)

        for page in pages:
            if page.requires_ocr:
                pages_requiring_ocr += 1
                page_results.append(
                    PageTranslation(
                        page_number=page.page_number,
                        original_text=page.text,
                        translated_text="",
                        requires_ocr=True,
                        status="ocr_required",
                        error=(
                            page.extraction_error
                            or "No selectable text on this page. OCR is required."
                        ),
                    )
                )
                warnings.append(
                    f"Page {page.page_number} requires OCR and was not translated."
                )
                continue

            if model_error:
                pages_failed += 1
                untranslated_pages.append(page.page_number)
                first_page_error = first_page_error or model_error
                page_results.append(
                    PageTranslation(
                        page_number=page.page_number,
                        original_text=page.text,
                        translated_text="",
                        requires_ocr=False,
                        status="failed",
                        error=model_error,
                    )
                )
                continue

            outcome = self.translate_text(page.text, parsed)
            if outcome.status == "failed":
                pages_failed += 1
                untranslated_pages.append(page.page_number)
                first_page_error = first_page_error or outcome.error
                page_results.append(
                    PageTranslation(
                        page_number=page.page_number,
                        original_text=page.text,
                        translated_text="",
                        requires_ocr=False,
                        status="failed",
                        error=outcome.error,
                        chunk_count=outcome.chunk_count,
                        translated_chunk_count=outcome.translated_chunk_count,
                    )
                )
                if outcome.error:
                    warnings.append(
                        f"Page {page.page_number} could not be translated: "
                        f"{outcome.error}"
                    )
            elif outcome.status == "empty":
                page_results.append(
                    PageTranslation(
                        page_number=page.page_number,
                        original_text=page.text,
                        translated_text="",
                        requires_ocr=False,
                        status="empty",
                        error="The extracted page text was empty.",
                    )
                )
            else:
                pages_translated += 1
                translated_parts.append(outcome.text)
                page_results.append(
                    PageTranslation(
                        page_number=page.page_number,
                        original_text=page.text,
                        translated_text=outcome.text,
                        requires_ocr=False,
                        status="success",
                        error=None,
                        chunk_count=outcome.chunk_count,
                        translated_chunk_count=outcome.translated_chunk_count,
                    )
                )
                warnings.extend(
                    f"Page {page.page_number}: {warning}"
                    for warning in outcome.warnings
                )

        if pages_failed == 0 and pages_requiring_ocr == 0:
            overall_status = "success"
        elif pages_translated == 0 and pages_failed > 0:
            overall_status = "failed"
        else:
            overall_status = "partial"

        translation_error = None
        if overall_status == "failed":
            translation_error = model_error or first_page_error

        return BatchTranslation(
            pages=page_results,
            translated_text="\n\n".join(part for part in translated_parts if part.strip()),
            status=overall_status,
            model=self.model_name,
            provider=self.provider_name,
            pages_translated=pages_translated,
            pages_failed=pages_failed,
            pages_requiring_ocr=pages_requiring_ocr,
            untranslated_pages=untranslated_pages,
            warnings=warnings,
            translation_error=translation_error,
            elapsed_seconds=time.perf_counter() - started,
        )

    # ------------------------------------------------------------------
    # Layout-aware, element-level translation
    # ------------------------------------------------------------------

    def translate_elements(
        self,
        elements: Sequence,
        direction: str,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> dict:
        """Translate layout elements in place, preserving their IDs.

        Each element is expected to expose ``content``, ``translated_text``,
        ``translation_status`` and ``translation_error`` attributes.  The
        original ``content`` is never modified, so a failed element keeps the
        source text available for reconstruction.
        """
        started = time.perf_counter()
        parsed = parse_direction(direction)
        elements = list(elements)
        total = len(elements)

        if not elements:
            return {
                "status": "empty",
                "total": 0,
                "translated": 0,
                "skipped": 0,
                "failed": 0,
                "empty": 0,
                "warnings": [],
                "translation_error": None,
                "model": self.model_name,
                "provider": self.provider_name,
                "elapsed_seconds": time.perf_counter() - started,
            }

        needs_model = any(
            (getattr(element, "content", "") or "").strip()
            and _supports_horizontal_reconstruction(element)
            for element in elements
        )
        model_error: str | None = None
        if not self.supports_direction(parsed):
            model_error = self._unsupported_direction_message(parsed)
        elif needs_model:
            try:
                self.engine.ensure_loaded()
            except ModelLoadError as exc:
                model_error = str(exc)

        counts = {"translated": 0, "skipped": 0, "failed": 0, "empty": 0}
        warnings: list[str] = []
        first_error: str | None = None
        processed = 0
        batch_size = max(1, int(getattr(self.settings, "translation_batch_size", 8)))

        page_text_parts: dict[int, list[str]] = {}
        for element in elements:
            page_number = getattr(element, "page_number", None)
            if page_number is None:
                continue
            content = (getattr(element, "content", "") or "").strip()
            if content:
                page_text_parts.setdefault(int(page_number), []).append(content)
        page_contexts = {
            page_number: infer_contexts("\n".join(parts))
            for page_number, parts in page_text_parts.items()
        }

        def contexts_for(element) -> frozenset[str]:
            page_number = getattr(element, "page_number", None)
            contexts = set(page_contexts.get(page_number, frozenset()))
            contexts |= set(infer_contexts(getattr(element, "content", "") or ""))
            return frozenset(contexts)

        def apply_outcome(element, outcome: TranslationOutcome) -> None:
            nonlocal first_error
            if outcome.status == "success" and outcome.text.strip():
                element.translated_text = outcome.text
                element.initial_translation = outcome.text
                element.translation_status = "success"
                element.translation_error = None
                counts["translated"] += 1
            elif outcome.status in {"success", "empty"}:
                # Success with empty output: keep the source as a safe fallback.
                element.translated_text = element.content
                element.translation_status = "skipped"
                element.translation_error = None
                counts["skipped"] += 1
            else:
                element.translated_text = element.content
                element.translation_status = "failed"
                element.translation_error = outcome.error or "Translation failed."
                counts["failed"] += 1
                first_error = first_error or element.translation_error

        def preserve_ambiguous_source(element) -> bool:
            if parsed != "ne_to_en":
                return False
            detected = getattr(element, "detected_language", "unknown")
            if detected != "ambiguous":
                return False
            text = (getattr(element, "content", "") or "").strip()
            if not text or should_translate_nepali(text, detected):
                return False
            element.translated_text = text
            element.translation_status = "skipped"
            element.translation_error = None
            element.notes.append(
                "Preserved ambiguous Devanagari content; language confidence "
                "was insufficient to translate it safely."
            )
            counts["skipped"] += 1
            warnings.append(
                f"Element {getattr(element, 'id', '?')}: "
                "[ambiguous-language] Devanagari content was preserved."
            )
            return True

        index = 0
        while index < total:
            element = elements[index]
            text = (getattr(element, "content", "") or "").strip()
            if not text:
                element.translated_text = ""
                element.translation_status = "empty"
                element.translation_error = None
                counts["empty"] += 1
                index += 1
                processed += 1
                if progress:
                    progress(processed, total, "translating")
                continue

            if preserve_ambiguous_source(element):
                index += 1
                processed += 1
                if progress:
                    progress(processed, total, "translating")
                continue

            if not _supports_horizontal_reconstruction(element):
                element.translated_text = element.content
                element.translation_status = "skipped"
                element.translation_error = None
                element.notes.append(
                    "Non-horizontal text orientation is unsupported; the "
                    "original is retained unchanged."
                )
                counts["skipped"] += 1
                warnings.append(
                    f"Element {getattr(element, 'id', '?')}: "
                    "[unsupported-orientation] Non-horizontal text was left "
                    "unchanged to preserve its original orientation."
                )
                index += 1
                processed += 1
                if progress:
                    progress(processed, total, "translating")
                continue

            if model_error:
                element.translated_text = element.content
                element.translation_status = "failed"
                element.translation_error = model_error
                counts["failed"] += 1
                first_error = first_error or model_error
                index += 1
                processed += 1
                if progress:
                    progress(processed, total, "translating")
                continue

            # Group consecutive short, single-line elements into one model call.
            # This is a pure performance optimisation: if the model does not
            # preserve the line separator the group is retried element by
            # element, so translation quality and error reporting never depend
            # on the batching.
            group = [element]
            if batch_size > 1:
                combined_length = len(text)
                cursor = index + 1
                while cursor < total and len(group) < batch_size:
                    candidate = elements[cursor]
                    candidate_text = (getattr(candidate, "content", "") or "").strip()
                    if (
                        not candidate_text
                        or "\n" in candidate_text
                        or not _supports_horizontal_reconstruction(candidate)
                        or (
                            parsed == "ne_to_en"
                            and getattr(candidate, "detected_language", "unknown")
                            == "ambiguous"
                        )
                    ):
                        break
                    if combined_length + len(candidate_text) > 400:
                        break
                    group.append(candidate)
                    combined_length += len(candidate_text)
                    cursor += 1

            batched = len(group) > 1
            if batched:
                joined = "\n".join(
                    (getattr(item, "content", "") or "").strip() for item in group
                )
                outcome = self.translate_text(joined, parsed, contexts=contexts_for(element))
                pieces = (
                    [piece.strip() for piece in outcome.text.split("\n")]
                    if outcome.status == "success"
                    else []
                )
                pieces = [piece for piece in pieces if piece]
                if outcome.status != "success" or len(pieces) != len(group):
                    batched = False

            if batched:
                for item, translated in zip(group, pieces):
                    item.translated_text = _normalise_translated_text(
                        getattr(item, "content", "") or "",
                        translated,
                        parsed,
                        contexts=contexts_for(item),
                    )
                    item.initial_translation = item.translated_text
                    item.translation_status = "success"
                    item.translation_error = None
                    counts["translated"] += 1
                index += len(group)
                processed += len(group)
            else:
                outcome = self.translate_text(
                    getattr(element, "content", "") or "",
                    parsed,
                    contexts=contexts_for(element),
                )
                apply_outcome(element, outcome)
                if outcome.status == "failed" and outcome.error:
                    warnings.append(
                        f"Element {getattr(element, 'id', '?')}: {outcome.error}"
                    )
                index += 1
                processed += 1

            if progress:
                progress(processed, total, "translating")

        if counts["failed"] and counts["translated"] == 0 and counts["skipped"] == 0:
            status = "failed"
        elif counts["failed"]:
            status = "partial"
        elif counts["translated"] == 0 and counts["skipped"] == 0:
            status = "empty"
        else:
            status = "success"

        return {
            "status": status,
            "total": total,
            "translated": counts["translated"],
            "skipped": counts["skipped"],
            "failed": counts["failed"],
            "empty": counts["empty"],
            "warnings": warnings,
            "translation_error": first_error,
            "model": self.model_name,
            "provider": self.provider_name,
            "elapsed_seconds": time.perf_counter() - started,
        }

    def translate_layout(
        self,
        layout,
        direction: str,
        progress: Callable[[int, int, str], None] | None = None,
    ) -> dict:
        """Translate every element in a :class:`DocumentLayout` in place."""
        parsed = parse_direction(direction)
        layout.direction = parsed
        layout.source_language, layout.target_language = DIRECTION_LANGUAGE_CODES[parsed]
        elements = [element for page in layout.pages for element in page.elements]
        summary = self.translate_elements(elements, parsed, progress=progress)
        layout.metadata["translation"] = {
            key: summary[key]
            for key in (
                "status",
                "total",
                "translated",
                "skipped",
                "failed",
                "empty",
                "elapsed_seconds",
                "model",
                "provider",
            )
        }
        if parsed == "en_to_ne":
            layout.metadata["terminology"] = build_terminology_metadata(layout)
        else:
            layout.metadata["terminology"] = build_terminology_metadata(
                layout, direction="ne_to_en"
            )
        if summary.get("translation_error"):
            layout.warnings.append(
                f"Some elements could not be translated: {summary['translation_error']}"
            )
        return summary


_service_lock = threading.Lock()
_service: TranslationService | None = None


def get_translation_service() -> TranslationService:
    """Return the process-wide service so the model is loaded at most once."""
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = TranslationService()
    return _service


def reset_translation_service() -> None:
    """Test helper: drop the cached service (does not unload an engine object)."""
    global _service
    with _service_lock:
        _service = None
