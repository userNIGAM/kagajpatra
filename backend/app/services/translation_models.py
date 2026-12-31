"""Optional translation engine adapters.

NLLB remains the default, free, offline-capable engine.  HPLT and IndicTrans2
are opt-in alternatives.  They are never selected silently: each provider
reports an explicit availability reason and raises a clear :class:`ModelLoadError`
instead of falling back to a different model or language pair.

Loading is intentionally sequential and lazy so a CPU-only machine does not
hold two large checkpoints in memory at the same time.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
import time
from dataclasses import dataclass

from app.config import Settings, get_settings
from app.services.translation_service import (
    DIRECTION_LANGUAGE_CODES,
    Direction,
    ModelLoadError,
    NLLBEngine,
    VALID_DIRECTIONS,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelAvailability:
    provider: str
    available: bool
    detail: str


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover - broken install
        return False


def check_availability(
    provider: str, settings: Settings | None = None
) -> ModelAvailability:
    """Report whether a provider can run here, without loading a model."""
    settings = settings or get_settings()
    provider = (provider or "nllb").strip().lower()

    if provider in {"nllb", "nllb-200"}:
        missing = [
            name
            for name in ("torch", "transformers")
            if not _module_available(name)
        ]
        if missing:
            return ModelAvailability(
                "nllb",
                False,
                "Missing dependencies: "
                + ", ".join(missing)
                + ". Install requirements-translation.txt.",
            )
        return ModelAvailability("nllb", True, "NLLB dependencies are installed.")

    if provider == "hplt":
        missing = [
            name
            for name in ("torch", "transformers", "sentencepiece")
            if not _module_available(name)
        ]
        if missing:
            return ModelAvailability(
                "hplt",
                False,
                "Missing dependencies: "
                + ", ".join(missing)
                + ". HPLT checkpoints also need a Hugging Face conversion.",
            )
        model_id = (settings.translation_model or "").strip()
        if model_id.upper().startswith("HPLT/"):
            return ModelAvailability(
                "hplt",
                False,
                "HPLT v2.0 Nepali-English checkpoints from the official "
                "repository are distributed in Marian (.npz) format, which "
                "Transformers cannot load directly. Convert the checkpoint to "
                "Hugging Face format and point KACHUWA_TRANSLATION_MODEL at the "
                "converted repository, or select the NLLB provider.",
            )
        return ModelAvailability(
            "hplt", True, "HPLT adapter dependencies are installed."
        )

    if provider in {"indictrans2", "indictrans"}:
        missing = [
            name
            for name in ("torch", "transformers", "IndicTransToolkit")
            if not _module_available(name)
        ]
        if missing:
            return ModelAvailability(
                "indictrans2",
                False,
                "Missing dependencies: "
                + ", ".join(missing)
                + ". Install IndicTransToolkit and requirements-translation.txt.",
            )
        return ModelAvailability(
            "indictrans2", True, "IndicTrans2 adapter dependencies are installed."
        )

    return ModelAvailability(
        provider,
        False,
        f"Unknown translation provider '{provider}'. Use nllb, hplt, or indictrans2.",
    )


def _derive_directions(model_id: str) -> frozenset[Direction]:
    """Infer a single-pair model's direction from its configured name."""
    folded = (model_id or "").casefold()
    has_ne_en = any(marker in folded for marker in ("ne-en", "nep-eng", "npi-eng"))
    has_en_ne = any(marker in folded for marker in ("en-ne", "eng-nep", "eng-npi"))
    if has_ne_en and not has_en_ne:
        return frozenset({"ne_to_en"})
    if has_en_ne and not has_ne_en:
        return frozenset({"en_to_ne"})
    return frozenset(VALID_DIRECTIONS)


class _LazySeq2SeqEngine:
    """Shared lazy-loading behaviour for optional Hugging Face engines."""

    provider_name = "seq2seq"
    language_style = "none"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.model_id = self.settings.translation_model
        self.supported_directions = _derive_directions(self.model_id)
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._torch = None
        self._tokenizer = None
        self._model = None
        self._processor = None
        self._load_error: str | None = None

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
        with self._lock:
            self._model = None
            self._tokenizer = None
            self._processor = None
            self._torch = None
        import gc

        gc.collect()

    def count_tokens(self, text: str) -> int:
        self.ensure_loaded()
        if not text:
            return 0
        assert self._tokenizer is not None
        try:
            return len(self._tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            return max(1, len(text.split())) * 2

    def translate(self, text: str, direction: Direction) -> str:
        if direction not in self.supported_directions:
            raise ModelLoadError(
                f"The configured {self.provider_name} checkpoint only supports "
                f"{sorted(self.supported_directions)}; it cannot translate "
                f"{direction}. Choose a compatible model or the NLLB provider."
            )
        self.ensure_loaded()
        with self._inference_lock:
            return self._translate_locked(text, direction)

    def _load(self) -> None:
        raise NotImplementedError

    def _translate_locked(self, text: str, direction: Direction) -> str:
        raise NotImplementedError

    def _common_load(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        torch.set_num_threads(max(1, self.settings.translation_torch_threads))
        if self.settings.translation_device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise ModelLoadError(
                    "KACHUWA_TRANSLATION_DEVICE is set to CUDA, but CUDA is not "
                    "available. Use KACHUWA_TRANSLATION_DEVICE=cpu on this machine."
                )
        kwargs = {
            "cache_dir": self.settings.translation_cache_dir,
            "local_files_only": self.settings.translation_local_files_only,
            "trust_remote_code": True,
        }
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, **kwargs)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, **kwargs)
        model.to(self.settings.translation_device)
        model.eval()
        return torch, tokenizer, model

    def _generate(self, text: str, direction: Direction) -> str:
        assert self._tokenizer is not None
        assert self._model is not None
        src_lang, target_lang = DIRECTION_LANGUAGE_CODES[direction]
        if self.language_style == "nllb":
            token_id = self._tokenizer.convert_tokens_to_ids(src_lang)
            if token_id != self._tokenizer.unk_token_id:
                self._tokenizer.src_lang = src_lang
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.settings.translation_max_input_tokens,
        ).to(self.settings.translation_device)
        generated = self._model.generate(
            **inputs,
            max_new_tokens=self.settings.translation_max_new_tokens,
            num_beams=max(1, self.settings.translation_num_beams),
            no_repeat_ngram_size=max(
                0, self.settings.translation_no_repeat_ngram_size
            ),
        )
        return self._tokenizer.batch_decode(
            generated, skip_special_tokens=True
        )[0].strip()

    def status(self) -> dict:
        dependencies = (
            _module_available("torch") and _module_available("transformers")
        )
        if self.is_loaded:
            detail = "Model is loaded and ready."
        elif self._load_error:
            detail = self._load_error
        else:
            availability = check_availability(self.provider_name, self.settings)
            detail = availability.detail if not availability.available else (
                "Model is not loaded yet. The first translation request will "
                "load it."
            )
        return {
            "provider": self.provider_name,
            "model": self.model_id,
            "loaded": self.is_loaded,
            "device": self.settings.translation_device,
            "dependencies_available": dependencies,
            "directions": sorted(self.supported_directions),
            "max_input_tokens": self.settings.translation_max_input_tokens,
            "max_new_tokens": self.settings.translation_max_new_tokens,
            "num_beams": self.settings.translation_num_beams,
            "detail": detail,
        }


class HPLTEngine(_LazySeq2SeqEngine):
    """HPLT adapter for a Hugging Face-converted single-pair checkpoint."""

    provider_name = "hplt"

    def _load(self) -> None:
        started = time.perf_counter()
        availability = check_availability("hplt", self.settings)
        if not availability.available:
            self._load_error = availability.detail
            raise ModelLoadError(availability.detail)
        try:
            self._torch, self._tokenizer, self._model = self._common_load()
            self._load_error = None
            logger.info(
                "HPLT model loaded in %.1fs", time.perf_counter() - started
            )
        except ModelLoadError:
            raise
        except Exception as exc:
            self._load_error = (
                f"Could not load the HPLT checkpoint '{self.model_id}'. Confirm "
                "it has been converted to Hugging Face format. Original error: "
                f"{type(exc).__name__}: {exc}"
            )
            raise ModelLoadError(self._load_error) from exc

    def _translate_locked(self, text: str, direction: Direction) -> str:
        return self._generate(text, direction)


class IndicTrans2Engine(_LazySeq2SeqEngine):
    """IndicTrans2 adapter using the official IndicTransToolkit processor."""

    provider_name = "indictrans2"

    def _load(self) -> None:
        started = time.perf_counter()
        availability = check_availability("indictrans2", self.settings)
        if not availability.available:
            self._load_error = availability.detail
            raise ModelLoadError(availability.detail)
        try:
            from IndicTransToolkit import IndicProcessor

            self._torch, self._tokenizer, self._model = self._common_load()
            self._processor = IndicProcessor(inference=True)
            self._load_error = None
            logger.info(
                "IndicTrans2 model loaded in %.1fs",
                time.perf_counter() - started,
            )
        except ImportError as exc:
            self._load_error = (
                "IndicTransToolkit is required for the IndicTrans2 provider. "
                "Install it in the backend virtual environment."
            )
            raise ModelLoadError(self._load_error) from exc
        except ModelLoadError:
            raise
        except Exception as exc:
            self._load_error = (
                f"Could not load the IndicTrans2 checkpoint '{self.model_id}'. "
                f"Original error: {type(exc).__name__}: {exc}"
            )
            raise ModelLoadError(self._load_error) from exc

    def _translate_locked(self, text: str, direction: Direction) -> str:
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._processor is not None
        src_lang, target_lang = DIRECTION_LANGUAGE_CODES[direction]
        batch = self._processor.preprocess_batch(
            [text], src_lang=src_lang, tgt_lang=target_lang
        )
        inputs = self._tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.settings.translation_max_input_tokens,
        ).to(self.settings.translation_device)
        generated = self._model.generate(
            **inputs,
            max_new_tokens=self.settings.translation_max_new_tokens,
            num_beams=max(1, self.settings.translation_num_beams),
        )
        decoded = self._tokenizer.batch_decode(
            generated, skip_special_tokens=True
        )
        outputs = self._processor.postprocess_batch(decoded, lang=target_lang)
        return (outputs[0] if outputs else "").strip()


class UnavailableEngine:
    """A configuration error surfaced at request time instead of startup."""

    def __init__(self, provider: str, detail: str) -> None:
        self.provider_name = provider or "unknown"
        self.model_id = "unavailable"
        self.supported_directions = frozenset(VALID_DIRECTIONS)
        self._detail = detail

    is_loaded = False

    def ensure_loaded(self) -> None:
        raise ModelLoadError(self._detail)

    def count_tokens(self, text: str) -> int:
        raise ModelLoadError(self._detail)

    def translate(self, text: str, direction: Direction) -> str:
        raise ModelLoadError(self._detail)

    def status(self) -> dict:
        return {
            "provider": self.provider_name,
            "model": None,
            "loaded": False,
            "dependencies_available": False,
            "directions": [],
            "detail": self._detail,
        }


def create_engine(settings: Settings | None = None):
    """Build the configured engine without silently substituting another."""
    settings = settings or get_settings()
    provider = (settings.translation_provider or "nllb").strip().lower()
    if provider in {"nllb", "nllb-200"}:
        return NLLBEngine(settings)
    if provider == "hplt":
        return HPLTEngine(settings)
    if provider in {"indictrans2", "indictrans"}:
        return IndicTrans2Engine(settings)
    return UnavailableEngine(
        provider,
        f"Unknown translation provider '{provider}'. Use nllb, hplt, or "
        "indictrans2.",
    )
