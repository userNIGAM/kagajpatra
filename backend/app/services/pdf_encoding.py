"""Decode PDF text that uses legacy Nepali ASCII-font encodings.

Many Nepali PDFs are produced with fonts such as Preeti, Kantipur, Sagarmatha
and HimChuli.  These fonts are usually embedded as Type1/CFF subsets whose
glyph names are ``MTnn`` where ``nn`` is the *original legacy byte code*.  The
PDF often has no usable ``/ToUnicode`` map, so PyMuPDF returns the raw PDF
character codes (frequently control characters) instead of Unicode.

This module turns those codes back into the legacy bytes and then converts the
legacy bytes to Unicode Devanagari using the vendored mapping tables.  Latin
fonts that use the same ``MTnn`` convention (for example ``Gen_Times``) are
decoded directly to ASCII.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import pymupdf

from app.services.legacy_nepali import FONT_MAPS
from app.services.legacy_nepali.converter import _convert_with_map

logger = logging.getLogger(__name__)

_MT_NAME_RE = re.compile(r"^MT(\d+)$")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ALLOWED_EXTRA = set("\u200c\u200d\u00a0\u2018\u2019\u201c\u201d\u2013\u2014\u2026")

# Font-name hints used when several legacy fonts share the same glyph
# placement.  Gen_HimChuli is a Preeti-compatible layout in practice.
_FONT_FAMILY_HINTS: tuple[tuple[str, str], ...] = (
    ("preeti", "preeti"),
    ("kantipur", "kantipur"),
    ("sagarmatha", "sagarmatha"),
    ("himchuli", "preeti"),
    ("himalb", "himalb"),
    ("himali", "himalb"),
    ("gorkhapatra", "preeti"),
    ("nayanepal", "preeti"),
    ("ganess", "preeti"),
)


def _font_family(font_name: str) -> str | None:
    lowered = font_name.lower()
    for hint, family in _FONT_FAMILY_HINTS:
        if hint in lowered:
            return family
    return None


def _glyph_to_char(glyph_name: str) -> str | None:
    """Resolve a glyph name to the character it represents.

    ``MTnn`` is the legacy byte code used by the original ASCII font.  A few
    PDFs also use standard glyph names or ``uniXXXX`` names.
    """
    match = _MT_NAME_RE.match(glyph_name)
    if match:
        value = int(match.group(1))
        if 0 <= value <= 0x10FFFF:
            return chr(value)
        return None
    if glyph_name == "space":
        return " "
    if glyph_name.startswith("uni") and len(glyph_name) >= 7:
        try:
            return chr(int(glyph_name[3:7], 16))
        except ValueError:
            return None
    if glyph_name.startswith("u") and 4 <= len(glyph_name) <= 7:
        try:
            return chr(int(glyph_name[1:], 16))
        except ValueError:
            return None
    if len(glyph_name) == 1:
        return glyph_name
    return None


def _parse_differences(document: pymupdf.Document, font_xref: int) -> dict[int, str]:
    """Parse a font's ``/Encoding /Differences`` array into code -> glyph name."""
    kind, value = document.xref_get_key(font_xref, "Encoding")
    encoding_object: str | None = None
    if kind == "xref":
        try:
            encoding_xref = int(value.split()[0])
            encoding_object = document.xref_object(encoding_xref, compressed=False)
        except (ValueError, IndexError):
            encoding_object = None
    elif kind in {"dict", "array"}:
        encoding_object = value
    if encoding_object is None:
        try:
            encoding_object = document.xref_object(font_xref, compressed=False)
        except Exception:  # pragma: no cover - defensive for malformed PDFs
            return {}

    match = re.search(r"/Differences\s*\[(.*?)\]", encoding_object, re.S)
    if not match:
        return {}

    codes: dict[int, str] = {}
    code: int | None = None
    for token in match.group(1).split():
        if token.startswith("/"):
            if code is not None:
                codes[code] = token[1:]
                code += 1
        else:
            try:
                code = int(token)
            except ValueError:
                code = None
    return codes


def _sanitize(text: str) -> str:
    """Remove decoding artefacts while preserving real text and punctuation."""
    result: list[str] = []
    for char in text:
        codepoint = ord(char)
        if char in "\n\r\t":
            result.append(" ")
        elif (
            _DEVANAGARI_RE.match(char)
            or 0x20 <= codepoint < 0x7F
            or char in _ALLOWED_EXTRA
        ):
            result.append(char)
        # Drop unmapped controls and extended bytes that have no mapping.
    cleaned = "".join(result)
    return re.sub(r"[ \t]+", " ", cleaned).strip()


@dataclass
class DecodeStats:
    """Accumulated character statistics for a decoded page.

    These statistics are used to decide whether a legacy text layer was decoded
    into usable Unicode or whether it is still garbage that should be replaced
    by OCR.
    """

    total_chars: int = 0
    devanagari_chars: int = 0
    latin_chars: int = 0
    legacy_chars: int = 0
    control_chars: int = 0
    unmapped_chars: int = 0

    def observe(self, text: str) -> None:
        for char in text:
            if char.isspace():
                continue
            self.total_chars += 1
            codepoint = ord(char)
            if "\u0900" <= char <= "\u097f":
                self.devanagari_chars += 1
            elif char.isalpha():
                self.latin_chars += 1
            elif _CONTROL_RE.match(char):
                self.control_chars += 1
            elif char in _ALLOWED_EXTRA or char in "0123456789.,;:!?()[]{}/%+-*=@#&'\"|<>_\\":
                continue
            elif 0x20 <= codepoint < 0x7F:
                continue
            else:
                self.unmapped_chars += 1

    @property
    def bad_ratio(self) -> float:
        if self.total_chars <= 0:
            return 0.0
        return (self.control_chars + self.unmapped_chars) / self.total_chars

    @property
    def has_script_signal(self) -> bool:
        return self.devanagari_chars > 0 or self.latin_chars >= 3

    @property
    def legacy_without_devanagari(self) -> bool:
        """True when legacy text was present but produced no Devanagari.

        That combination almost always means the font map did not match the
        document and the extracted text is not safe to translate.
        """
        return self.legacy_chars >= 10 and self.devanagari_chars == 0

    def to_dict(self) -> dict[str, int | float | bool]:
        return {
            "total_chars": self.total_chars,
            "devanagari_chars": self.devanagari_chars,
            "latin_chars": self.latin_chars,
            "legacy_chars": self.legacy_chars,
            "control_chars": self.control_chars,
            "unmapped_chars": self.unmapped_chars,
            "bad_ratio": round(self.bad_ratio, 4),
            "has_script_signal": self.has_script_signal,
        }


@dataclass
class PageTextDecoder:
    """Decode the text layer of a single PDF page."""

    page: pymupdf.Page
    _fonts: dict[str, tuple[dict[int, str], str | None, str]] = field(
        default_factory=dict
    )
    legacy_fonts: set[str] = field(default_factory=set)
    stats: DecodeStats = field(default_factory=DecodeStats)

    def __post_init__(self) -> None:
        document = self.page.parent
        for entry in self.page.get_fonts(full=True):
            if len(entry) < 4:
                continue
            xref, _ext, _kind, basefont = entry[:4]
            short_name = str(basefont).split("+")[-1]
            try:
                codes = _parse_differences(document, int(xref))
            except Exception:  # pragma: no cover - defensive for malformed PDFs
                logger.debug("Could not read encoding for font %s", basefont)
                codes = {}
            family = _font_family(short_name)
            if family:
                self.legacy_fonts.add(short_name)
            self._fonts[short_name] = (codes, family, str(basefont))

    @property
    def has_legacy_fonts(self) -> bool:
        return bool(self.legacy_fonts)

    def decode(self, text: str, font_name: str) -> str:
        if not text:
            return text
        short_name = font_name.split("+")[-1]
        codes, family, _full_name = self._fonts.get(short_name, ({}, None, short_name))
        if not codes and family is None:
            return text

        legacy_bytes: list[str] = []
        for char in text:
            # Every character must go through the font map.  In particular a
            # raw U+0020 is not necessarily a space: in Preeti-compatible fonts
            # code 32 is a real letter (MT110 = ल).  Genuine space glyphs have
            # their own code (usually 9 → MT32) and resolve to " " here.
            glyph_name = codes.get(ord(char))
            replacement = _glyph_to_char(glyph_name) if glyph_name else None
            legacy_bytes.append(replacement if replacement is not None else char)

        decoded = "".join(legacy_bytes)
        if family:
            try:
                decoded = _convert_with_map(decoded, FONT_MAPS[family])
            except Exception:  # pragma: no cover - converters are deterministic
                logger.warning(
                    "Legacy font conversion failed for %s; keeping raw bytes.",
                    short_name,
                    exc_info=True,
                )
            self.stats.legacy_chars += len(decoded)
        self.stats.observe(decoded)
        return _sanitize(decoded)
