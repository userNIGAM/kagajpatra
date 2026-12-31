"""Conservative script/content classification for PDF translation.

Script detection is not a language detector: Devanagari is also used for
Hindi, Sanskrit, names, and quotations.  This module therefore returns
``ambiguous`` when there is not enough Nepali evidence.  Callers can preserve
ambiguous content and expose the uncertainty instead of silently translating
it as Nepali.

The classifier uses whole-word function words and inflectional suffixes that
are distinctive of Nepali.  Hindi counter-evidence lowers the score, and a
short Devanagari label with no evidence remains ambiguous.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_NUMBER_RE = re.compile(r"^[\s\d०-९,.:%/+()\-–—‐‑]+$")
_CURRENCY_RE = re.compile(
    r"(?i)(?<![A-Za-z])(?:NPR|Rs\.?|रु\.?|USD|INR|EUR|GBP|JPY|CNY|"
    r"AUD|CAD|CHF|BDT|PKR|SGD|AED|SAR)(?![A-Za-z])|[$€£¥₹]"
)
_DEVANAGARI_WORD_RE = re.compile(r"[\u0900-\u097F]+")

# Whole-word Nepali function words.  These do not occur in ordinary Hindi
# prose (Hindi uses है, से, तक, के साथ, भी, and similar forms instead).
_NEPALI_STRONG_WORDS = frozenset(
    {
        "छ", "छन्", "छैन", "छैनन्", "हो", "हुन्", "हुन्छ", "हुँदैन",
        "थियो", "थिए", "थिइन्", "लाई", "बाट", "देखि", "सम्म", "सँग",
        "पनि", "गर्नु", "गर्ने", "गर्नुपर्ने", "गरेको", "गरिएको",
        "भएको", "भयो", "भएपछि", "हुने", "पर्छ", "पर्ने", "गर्छ",
        "दिन्छ", "लिन्छ", "सक्छ", "नगर्नु", "नहुने", "हुनुपर्ने",
        "गरिने", "गरिनेछ", "हुनेछ", "भएमा", "अनुसार", "अन्तर्गत",
        "मार्फत", "बाहेक", "विरुद्ध", "अधीनमा", "तर्फ", "वापत",
    }
)
# Frequent Nepali content words also act as weak positive evidence.
_NEPALI_WORDS = frozenset(
    {
        "नमस्ते", "संसार", "नेपाल", "नेपाली", "कागजात", "निवेदन",
        "आवेदन", "मिति", "नाम", "ठेगाना", "हस्ताक्षर", "विवरण",
        "कार्यालय", "सरकार", "विद्यालय", "विश्वविद्यालय", "प्रमाणपत्र",
        "आर्थिक", "प्रतिवेदन", "परियोजना", "समिति", "अधिकृत",
        "प्रमाणित", "राजधानी", "नगरपालिका", "गाउँपालिका", "जिल्ला",
        "प्रदेश", "वडा", "बजेट", "रकम", "खर्च", "आय", "कर",
        "भुक्तानी", "प्रशिक्षण", "अनुगमन", "मूल्याङ्कन", "विकास",
        "स्वीकृति", "अनुमति", "जिम्मेवार", "सम्बन्धित", "कानून",
        # Shared administrative vocabulary used in Nepali office documents.
        # These words also occur in Hindi, so they remain weak evidence and
        # never override Hindi counter-evidence; they only stop a common form
        # label from being treated as an unidentifiable name.
        "पत्र", "संख्या", "विषय", "सन्दर्भ", "बमोजिम", "प्रयोजन",
        "दर्ता", "चलानी", "पेश", "पेस", "स्वीकृत", "तह",
        "सूचना", "जानकारी", "निर्णय", "बैठक",
        "कार्यक्रम", "योजना", "प्रगति", "हिसाब", "लेखा", "शुल्क",
    }
)
# Whole-word Hindi evidence.  It does not by itself prove Hindi, but it keeps
# a short Hindi quotation from being auto-translated as Nepali.
_HINDI_STRONG_WORDS = frozenset(
    {
        "है", "हैं", "था", "थे", "थी", "नहीं", "क्या", "क्यों", "और",
        "हुआ", "हुई", "गया", "गई", "रहा", "रही", "करना", "करता",
        "करती", "होगा", "होगी", "में", "से", "तक", "साथ", "भी",
        "क्योंकि", "जबकि", "अपने", "उनके", "इसके",
    }
)
_NEPALI_SUFFIXES = ("हरू", "हरु", "लाई", "बाट", "देखि", "सम्म", "सँग", "को", "मा", "ले")


@dataclass(frozen=True)
class ContentClassification:
    language: str
    kind: str
    confidence: float
    reason: str


def _words(text: str) -> list[str]:
    return _DEVANAGARI_WORD_RE.findall(text or "")


def classify_text(text: str) -> ContentClassification:
    """Classify text without pretending that script alone proves language."""
    value = (text or "").strip()
    if not value:
        return ContentClassification("unknown", "empty", 1.0, "empty")
    if _NUMBER_RE.fullmatch(value):
        return ContentClassification("neutral", "protected", 1.0, "number/date/currency")
    if re.search(r"[0-9०-९]", value) and _NUMBER_RE.fullmatch(
        _CURRENCY_RE.sub("", value)
    ):
        return ContentClassification("neutral", "protected", 1.0, "number/date/currency")

    has_deva = bool(_DEVANAGARI_RE.search(value))
    has_latin = bool(_LATIN_RE.search(value))
    if not has_deva:
        if has_latin:
            return ContentClassification("english", "text", 0.99, "Latin script")
        return ContentClassification("neutral", "symbolic", 0.8, "no translatable script")

    words = _words(value)
    word_set = set(words)
    strong_hits = len(word_set & _NEPALI_STRONG_WORDS)
    lexical_hits = len(word_set & _NEPALI_WORDS)
    hindi_hits = len(word_set & _HINDI_STRONG_WORDS)
    suffix_hits = sum(
        1
        for word in words
        if len(word) > 2 and any(word.endswith(suffix) for suffix in _NEPALI_SUFFIXES)
    )
    confidence = 0.0
    nepali_evidence = strong_hits + lexical_hits
    if nepali_evidence and nepali_evidence > hindi_hits:
        confidence = min(0.99, 0.74 + 0.05 * min(5, nepali_evidence))
        language = "mixed" if has_latin else "nepali"
        reason = "Nepali function words/lexicon"
        return ContentClassification(language, "text", confidence, reason)
    if suffix_hits >= 2 and not hindi_hits:
        # Several Nepali inflections and no Hindi counter-evidence.
        confidence = min(0.88, 0.62 + 0.05 * suffix_hits)
        language = "mixed" if has_latin else "nepali"
        return ContentClassification(
            language, "text", confidence, "Nepali inflectional suffixes"
        )

    # A short Devanagari label can be a name, Hindi, Sanskrit, or Nepali.
    # Preserve it unless a caller has document-level evidence.
    return ContentClassification(
        "ambiguous",
        "text",
        0.45 if not hindi_hits else 0.35,
        "Devanagari without sufficient Nepali lexical evidence",
    )


def should_translate_nepali(text: str, detected_language: str | None = None) -> bool:
    """Return whether source text is safe to send to the Nepali translator."""
    classification = classify_text(text)
    language = detected_language or classification.language
    return language in {"nepali", "mixed"}
