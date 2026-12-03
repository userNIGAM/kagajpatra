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
  no dictionary or hardcoded translation is ever used.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Literal, Protocol, Sequence

from app.config import Settings, get_settings
from app.services.pdf_extractor import ExtractedPage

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


class TranslationError(Exception):
    """Base class for translation failures."""


class InvalidDirectionError(TranslationError):
    """Raised when the requested direction is not one of the two supported ones."""


class ModelLoadError(TranslationError):
    """Raised when the local model cannot be imported, downloaded, or loaded."""


class TranslationGenerationError(TranslationError):
    """Raised when the model fails while generating a translation."""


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
        self.engine: TranslationEngine = engine or NLLBEngine(self.settings)

    @property
    def provider_name(self) -> str:
        return self.engine.provider_name

    @property
    def model_name(self) -> str:
        return self.engine.model_id

    def status(self) -> dict:
        return self.engine.status()

    def translate_text(self, text: str, direction: str) -> TranslationOutcome:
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

        model_error: str | None = None
        try:
            self.engine.ensure_loaded()
        except ModelLoadError as exc:
            model_error = str(exc)

        counts = {"translated": 0, "skipped": 0, "failed": 0, "empty": 0}
        warnings: list[str] = []
        first_error: str | None = None
        processed = 0
        batch_size = max(1, int(getattr(self.settings, "translation_batch_size", 8)))

        def apply_outcome(element, outcome: TranslationOutcome) -> None:
            nonlocal first_error
            if outcome.status == "success" and outcome.text.strip():
                element.translated_text = outcome.text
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
                    if not candidate_text or "\n" in candidate_text:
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
                outcome = self.translate_text(joined, parsed)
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
                    item.translated_text = translated
                    item.translation_status = "success"
                    item.translation_error = None
                    counts["translated"] += 1
                index += len(group)
                processed += len(group)
            else:
                outcome = self.translate_text(
                    getattr(element, "content", "") or "", parsed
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
