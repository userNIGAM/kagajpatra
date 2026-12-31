"""Application configuration.

Everything here is driven by environment variables so the translation model can
be changed without touching application code.  Nothing in this module imports
PyTorch or Transformers; those imports are deliberately deferred to the
translation engine so the API can start (and unit tests can run) without the
large ML dependencies installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:  # optional convenience; environment variables always work without it
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:  # pragma: no cover - dependency is in requirements.txt
    pass

# The upload limit is part of the public API contract and is mirrored in the
# frontend.  Keep both in sync if it ever changes.
MAX_PDF_BYTES = 25 * 1024 * 1024

BACKEND_DIR = Path(__file__).resolve().parents[1]


def _first_existing(paths: list[str]) -> str | None:
    for candidate in paths:
        if candidate and Path(candidate).exists():
            return str(Path(candidate))
    return None


def _default_tesseract_cmd() -> str:
    configured = os.getenv("KACHUWA_TESSERACT_CMD")
    if configured:
        return configured.strip()
    windows = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    return windows if Path(windows).exists() else "tesseract"


def _default_nepali_font() -> str | None:
    return _first_existing(
        [
            os.getenv("KACHUWA_NEPALI_FONT", ""),
            r"C:\Windows\Fonts\Nirmala.ttf",
            r"C:\Windows\Fonts\NirmalaS.ttf",
            r"C:\Windows\Fonts\mangal.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf",
            "/System/Library/Fonts/Devanagari Sangam MN.ttc",
        ]
    )


def _default_nepali_bold_font() -> str | None:
    return _first_existing(
        [
            os.getenv("KACHUWA_NEPALI_BOLD_FONT", ""),
            r"C:\Windows\Fonts\NirmalaB.ttf",
            r"C:\Windows\Fonts\NirmalaS.ttf",
        ]
    )


def _default_output_dir() -> str:
    configured = os.getenv("KACHUWA_OUTPUT_DIR")
    if configured:
        return configured.strip()
    return str(BACKEND_DIR / "storage" / "jobs")


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Kachuwa backend."""

    max_pdf_bytes: int
    cors_origins: tuple[str, ...]

    translation_provider: str
    translation_model: str
    translation_device: str
    translation_dtype: str
    translation_quantize: str
    translation_cache_dir: str | None
    translation_max_input_tokens: int
    translation_max_new_tokens: int
    translation_num_beams: int
    translation_no_repeat_ngram_size: int
    translation_torch_threads: int
    translation_local_files_only: bool
    translation_warmup_on_startup: bool

    # OCR
    tesseract_cmd: str
    ocr_languages: str
    ocr_dpi: int
    ocr_psm: int
    ocr_min_confidence: float
    ocr_preprocess: bool
    ocr_preprocess_low_dpi: float
    ocr_detect_orientation: bool
    ocr_orientation_min_confidence: float
    signature_auto_replace_min_confidence: float

    # Layout analysis / reconstruction
    min_digital_text_chars: int
    translation_batch_size: int
    reconstruction_min_font_scale: float
    reconstruction_min_font_size: float
    nepali_font_path: str | None
    nepali_bold_font_path: str | None
    latin_font_path: str | None

    # Background jobs
    output_dir: str
    job_ttl_seconds: int
    job_timeout_seconds: int
    max_concurrent_jobs: int

    # Optional remote translation verification. Disabled by default.
    verification_enabled: bool = False
    verification_provider: str = "gemini"
    verification_model: str = ""
    verification_api_key: str | None = None
    verification_batch_size: int = 4
    verification_timeout_seconds: int = 45
    verification_min_confidence: float = 0.85
    verification_max_new_tokens: int = 768
    verification_unload_primary: bool = True

    @property
    def max_pdf_mb(self) -> float:
        return self.max_pdf_bytes / (1024 * 1024)


def _default_threads() -> int:
    # The target machine is a 2-core / 4-thread i5-7200U.  PyTorch is usually
    # fastest when the thread count matches physical cores, so use about half
    # the logical CPU count and cap it at 4.
    logical = os.cpu_count() or 2
    return max(1, min(4, logical // 2))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    origins = _env_str(
        "KACHUWA_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    )
    cache_dir = os.getenv("KACHUWA_MODEL_CACHE_DIR") or os.getenv("HF_HOME")
    return Settings(
        max_pdf_bytes=_env_int("KACHUWA_MAX_PDF_BYTES", MAX_PDF_BYTES),
        cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
        translation_provider=_env_str("KACHUWA_TRANSLATION_PROVIDER", "nllb"),
        # Single checkpoint, both directions, ~2.46 GB download.  Override with
        # any compatible NLLB checkpoint (for example the 1.3B variant) or with
        # an engine registered in translation_service.py.
        translation_model=_env_str(
            "KACHUWA_TRANSLATION_MODEL",
            "facebook/nllb-200-distilled-600M",
        ),
        translation_device=_env_str("KACHUWA_TRANSLATION_DEVICE", "cpu"),
        translation_dtype=_env_str("KACHUWA_TRANSLATION_DTYPE", "float32"),
        translation_quantize=_env_str("KACHUWA_TRANSLATION_QUANTIZE", "none").lower(),
        translation_cache_dir=cache_dir or None,
        # NLLB's distilled checkpoint has a 1024-token position limit and gets
        # slower super-linearly.  384 source tokens is a safe CPU-friendly
        # chunk that still keeps whole paragraphs together in most PDFs.
        translation_max_input_tokens=_env_int(
            "KACHUWA_MAX_INPUT_TOKENS", 384, minimum=32
        ),
        translation_max_new_tokens=_env_int(
            "KACHUWA_MAX_NEW_TOKENS", 768, minimum=32
        ),
        translation_num_beams=_env_int("KACHUWA_NUM_BEAMS", 2, minimum=1),
        translation_no_repeat_ngram_size=_env_int(
            "KACHUWA_NO_REPEAT_NGRAM_SIZE", 3, minimum=0
        ),
        translation_torch_threads=_env_int(
            "KACHUWA_TORCH_THREADS", _default_threads(), minimum=1
        ),
        translation_local_files_only=_env_bool(
            "KACHUWA_TRANSLATION_LOCAL_FILES_ONLY", False
        ),
        translation_warmup_on_startup=_env_bool(
            "KACHUWA_WARMUP_ON_STARTUP", False
        ),
        tesseract_cmd=_default_tesseract_cmd(),
        ocr_languages=_env_str("KACHUWA_OCR_LANG", "nep+eng"),
        ocr_dpi=_env_int("KACHUWA_OCR_DPI", 300, minimum=150),
        ocr_psm=_env_int("KACHUWA_OCR_PSM", 3, minimum=0),
        ocr_min_confidence=_env_float("KACHUWA_OCR_MIN_CONFIDENCE", 40.0),
        ocr_preprocess=_env_bool("KACHUWA_OCR_PREPROCESS", True),
        ocr_preprocess_low_dpi=_env_float(
            "KACHUWA_OCR_PREPROCESS_LOW_DPI", 150.0
        ),
        ocr_detect_orientation=_env_bool(
            "KACHUWA_OCR_DETECT_ORIENTATION", True
        ),
        ocr_orientation_min_confidence=max(
            0.0,
            min(100.0, _env_float("KACHUWA_OCR_ORIENTATION_MIN_CONFIDENCE", 10.0)),
        ),
        signature_auto_replace_min_confidence=max(
            0.5,
            min(
                1.0,
                _env_float(
                    "KACHUWA_SIGNATURE_AUTO_REPLACE_MIN_CONFIDENCE", 0.85
                ),
            ),
        ),
        min_digital_text_chars=_env_int(
            "KACHUWA_MIN_DIGITAL_TEXT_CHARS", 20, minimum=1
        ),
        translation_batch_size=_env_int(
            "KACHUWA_TRANSLATION_BATCH_SIZE", 1, minimum=1
        ),
        reconstruction_min_font_scale=max(
            0.2,
            min(1.0, _env_float("KACHUWA_RECONSTRUCTION_MIN_FONT_SCALE", 0.55)),
        ),
        reconstruction_min_font_size=max(
            4.0, _env_float("KACHUWA_RECONSTRUCTION_MIN_FONT_SIZE", 6.0)
        ),
        nepali_font_path=_default_nepali_font(),
        nepali_bold_font_path=_default_nepali_bold_font(),
        latin_font_path=(
            os.getenv("KACHUWA_LATIN_FONT", "").strip() or None
        ),
        output_dir=_default_output_dir(),
        job_ttl_seconds=_env_int("KACHUWA_JOB_TTL_SECONDS", 7200, minimum=60),
        job_timeout_seconds=_env_int(
            "KACHUWA_JOB_TIMEOUT_SECONDS", 3600, minimum=60
        ),
        max_concurrent_jobs=_env_int("KACHUWA_MAX_CONCURRENT_JOBS", 1, minimum=1),
        verification_enabled=_env_bool("KACHUWA_VERIFICATION_ENABLED", False),
        verification_provider=_env_str(
            "KACHUWA_VERIFICATION_PROVIDER", "gemini"
        ).lower(),
        verification_model=_env_str(
            "KACHUWA_VERIFICATION_MODEL", "gemini-3.8-flash"
        ),
        verification_api_key=(
            os.getenv("KACHUWA_VERIFICATION_API_KEY", "").strip() or None
        ),
        verification_batch_size=min(
            8, _env_int("KACHUWA_VERIFICATION_BATCH_SIZE", 4, minimum=1)
        ),
        verification_timeout_seconds=_env_int(
            "KACHUWA_VERIFICATION_TIMEOUT_SECONDS", 45, minimum=5
        ),
        verification_min_confidence=max(
            0.0,
            min(1.0, _env_float("KACHUWA_VERIFICATION_MIN_CONFIDENCE", 0.85)),
        ),
        verification_max_new_tokens=min(
            2048,
            _env_int("KACHUWA_VERIFICATION_MAX_NEW_TOKENS", 768, minimum=32),
        ),
        verification_unload_primary=_env_bool(
            "KACHUWA_VERIFICATION_UNLOAD_PRIMARY", True
        ),
    )
