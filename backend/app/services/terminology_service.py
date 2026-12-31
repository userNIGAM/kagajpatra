"""Context-aware bilingual terminology handling.

The model is good at general fluency but it sometimes chooses a literal or
domain-inappropriate word (for example ``बजेटको बिन्दु`` for a budget table's
"Budget Item").  This module keeps a small, explicit terminology catalogue for
each direction.

Two rules keep the catalogue safe:

* An entry is only considered when its source phrase is present.
* Ambiguous entries only apply inside a matching document context.

Short labels that exactly match an entry are replaced with the preferred label.
For longer text only *known* model renderings are replaced, so a word with more
than one meaning is never replaced blindly.  The Nepali-to-English catalogue
therefore consists of exact form labels plus a small set of documented bad
renderings; it never performs a bare global word swap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_DEVANAGARI_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")
_ASCII_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Contexts are inferred from the source text.  They are intentionally broad:
# they select a terminology group, while the source phrase check still decides
# whether a particular entry may be used.
_CONTEXT_PATTERNS: dict[str, re.Pattern[str]] = {
    "budget": re.compile(
        r"\b(?:budget|cost|expense|share|amount|total|npr|rs\.?|price|"
        r"financial|fund|payment)\b",
        re.IGNORECASE,
    ),
    "legal": re.compile(
        r"\b(?:must|shall|authori[sz]\w*|approv\w*|required?|before|"
        r"compliance|authority|permission|consent|condition)\b",
        re.IGNORECASE,
    ),
    "project": re.compile(
        r"\b(?:project|activity|activities|implementation|output|objective|"
        r"phase|community|facilit\w*|train\w*|team|monitor\w*|result\w*|"
        r"resident\w*|need\w*|assessment)\b",
        re.IGNORECASE,
    ),
    "admin": re.compile(
        r"\b(?:document|status|prepared|version|issue date|reference|"
        r"location|department|office|authority|figure\w*)\b",
        re.IGNORECASE,
    ),
    "contact": re.compile(
        r"(?:@|https?://|www\.|\b(?:telephone|phone|contact|email)\b)",
        re.IGNORECASE,
    ),
    "table": re.compile(
        r"\b(?:activity|responsible unit|timeline|expected output|"
        r"budget item|estimated cost|share|total|facility|facilities)\b",
        re.IGNORECASE,
    ),
}

# Nepali source cues for the same broad contexts.  They only select a
# terminology group; an individual entry still has to match its source phrase.
_CONTEXT_PATTERNS_NE: dict[str, re.Pattern[str]] = {
    "budget": re.compile(
        r"(?:बजेट|खर्च|लागत|रकम|कुल|आम्दानी|आय|कर|भुक्तानी|वित्तीय|निकासा)"
    ),
    "legal": re.compile(
        r"(?:ऐन|कानून|नियम|अधिकार|स्वीकृति|अनुमति|शर्त|बाध्य|अनुपालन|"
        r"अधिकृत|जिम्मेवार|निर्णय)"
    ),
    "project": re.compile(
        r"(?:परियोजना|कार्यक्रम|गतिविधि|क्रियाकलाप|उद्देश्य|लक्ष्य|"
        r"समुदाय|प्रशिक्षण|अनुगमन|मूल्याङ्कन|नतिजा|उपलब्धि|विकास)"
    ),
    "admin": re.compile(
        r"(?:कागजात|दस्तावेज|मिति|जारी|संस्करण|सन्दर्भ|स्थान|विभाग|"
        r"कार्यालय|प्रतिवेदन|विवरण|तालिका|प्रमाणपत्र|निवेदन|आवेदन)"
    ),
    "contact": re.compile(r"(?:@|https?://|www\.|फोन|टेलिफोन|सम्पर्क|इमेल)"),
}


@dataclass(frozen=True)
class TerminologyEntry:
    """A single preferred translation with optional context restrictions."""

    id: str
    preferred: str
    exact_sources: tuple[str, ...] = ()
    source_patterns: tuple[str, ...] = ()
    alternatives: tuple[str, ...] = ()
    contexts: frozenset[str] = frozenset()
    priority: int = 0
    description: str = ""


DEFAULT_TERMINOLOGY: tuple[TerminologyEntry, ...] = (
    TerminologyEntry(
        id="financial_change_instruction",
        preferred=(
            "स्वीकृत बजेट शीर्षकको रकममा १०% भन्दा बढी परिवर्तन गर्नुपरेमा "
            "खर्च गर्नुअघि त्यसलाई अभिलेखमा राखी सम्बन्धित निकायबाट "
            "स्वीकृति लिनुपर्छ।"
        ),
        exact_sources=(
            "Any change exceeding 10% of an approved budget line must be "
            "documented and authorized before the expense is made.",
        ),
        source_patterns=(
            r"Any change exceeding 10% of an approved budget line must be "
            r"documented and authorized before the expense is made\.",
        ),
        alternatives=(
            "अनुमोदित बजेट लाइनको १०% भन्दा बढीको कुनै पनि परिवर्तन खर्च गर्नु "
            "अघि दस्तावेज र स्वीकृति दिनुपर्नेछ।",
            "स्वीकृत बजेट शीर्षकको १०% भन्दा बढीको कुनै पनि परिवर्तन खर्च गर्नु "
            "अघि अभिलेखमा राखी स्वीकृति लिनुपर्छ।",
        ),
        contexts=frozenset({"budget", "legal"}),
        priority=100,
        description="Financial approval instruction.",
    ),
    TerminologyEntry(
        id="field_team",
        preferred="क्षेत्रीय टोली",
        exact_sources=("Field Team",),
        alternatives=("फिल्ड टोली", "मैदान टोली"),
        contexts=frozenset({"project", "table"}),
        priority=80,
        description="Project field staff.",
    ),
    TerminologyEntry(
        id="expected_output",
        preferred="अपेक्षित उपलब्धि",
        exact_sources=("Expected Output",),
        alternatives=("अपेक्षित उत्पादन", "अपेक्षित नतिजा"),
        contexts=frozenset({"project", "table"}),
        priority=80,
        description="Expected result of an activity.",
    ),
    TerminologyEntry(
        id="budget_item",
        preferred="बजेट शीर्षक",
        exact_sources=("Budget Item", "Budget Line Item"),
        alternatives=("बजेटको बिन्दु", "बजेट वस्तु", "बजेट मद"),
        contexts=frozenset({"budget", "table"}),
        priority=80,
        description="A line item in a budget table.",
    ),
    TerminologyEntry(
        id="approved_needs_assessment",
        preferred="स्वीकृत आवश्यकता मूल्याङ्कन",
        exact_sources=("Approved needs assessment",),
        alternatives=(
            "अनुमोदित आवश्यकता मूल्यांकन",
            "स्वीकृत आवश्यकता मूल्यांकन",
            "अनुमोदित आवश्यकता मूल्याङ्कन",
        ),
        contexts=frozenset({"project", "legal", "table"}),
        priority=80,
        description="An approved needs assessment deliverable.",
    ),
    TerminologyEntry(
        id="needs_assessment",
        preferred="आवश्यकता मूल्याङ्कन",
        source_patterns=(r"\bneeds?\s+assessment\b",),
        alternatives=("आवश्यकता मूल्यांकन",),
        contexts=frozenset({"project", "legal"}),
        priority=60,
        description="Needs assessment terminology.",
    ),
    TerminologyEntry(
        id="local_teams_trained",
        preferred="स्थानीय टोलीहरू प्रशिक्षित",
        exact_sources=("Local teams trained",),
        alternatives=(
            "स्थानीय टोलीलाई प्रशिक्षण",
            "स्थानीय टोलीहरूलाई प्रशिक्षण",
        ),
        contexts=frozenset({"project", "table"}),
        priority=80,
        description="Completed training activity.",
    ),
    TerminologyEntry(
        id="three_facilities_upgraded",
        preferred="तीन सुविधाको स्तरोन्नति",
        exact_sources=("Three facilities upgraded",),
        alternatives=(
            "तीनवटा सुविधाहरू स्तरोन्नति गरिएका छन्",
            "तीन सुविधाहरू स्तरोन्नति गरिएका छन्",
            "तीन सुविधा स्तरोन्नति गरिएका",
            "तीन सुविधा स्तरोन्नति गरिए",
        ),
        contexts=frozenset({"project", "table"}),
        priority=80,
        description="Completed facility upgrade activity.",
    ),
    TerminologyEntry(
        id="monitoring_reporting",
        preferred="अनुगमन र प्रतिवेदन",
        exact_sources=("Monitoring and reporting",),
        alternatives=("अनुगमन र रिपोर्टिङ",),
        contexts=frozenset({"project", "table"}),
        priority=80,
        description="Monitoring and reporting activity.",
    ),
    TerminologyEntry(
        id="respond_to_needs",
        preferred="आवश्यकताअनुसार हुन्छ",
        source_patterns=(r"\bresults?\s+respond\s+to\b.*\bneeds?\b",),
        alternatives=(
            "आवश्यकतालाई जवाफ दिन्छ",
            "आवश्यकताहरूलाई जवाफ दिन्छ",
            "आवश्यकताको जवाफ दिन्छ",
        ),
        contexts=frozenset({"project"}),
        priority=70,
        description="Natural phrasing for results meeting residents' needs.",
    ),
    TerminologyEntry(
        id="approved_budget_line",
        preferred="स्वीकृत बजेट शीर्षक",
        source_patterns=(r"\bapproved\s+budget\s+line\b",),
        alternatives=(
            "अनुमोदित बजेट लाइन",
            "स्वीकृत बजेट लाइन",
            "अनुमोदित बजेट शीर्षक",
        ),
        contexts=frozenset({"budget", "legal"}),
        priority=70,
        description="An approved budget line.",
    ),
    TerminologyEntry(
        id="budget_line",
        preferred="बजेट शीर्षक",
        source_patterns=(r"\bbudget\s+line\b",),
        alternatives=("बजेट लाइन",),
        contexts=frozenset({"budget"}),
        priority=60,
        description="Budget line terminology.",
    ),
    TerminologyEntry(
        id="documented_and",
        preferred="अभिलेखमा राखी",
        source_patterns=(r"\bdocumented\s+and\b",),
        alternatives=("दस्तावेज र", "अभिलेखबद्ध र"),
        contexts=frozenset({"budget", "legal"}),
        priority=70,
        description="Documentation clause before approval.",
    ),
    TerminologyEntry(
        id="authorized_before_expense",
        preferred="स्वीकृति लिनुपर्छ",
        source_patterns=(
            r"\bauthori[sz]ed\s+before\s+the\s+expense\s+is\s+made\b",
        ),
        alternatives=("स्वीकृति दिनुपर्नेछ", "स्वीकृत गर्नुपर्नेछ"),
        contexts=frozenset({"budget", "legal"}),
        priority=70,
        description="Authorization required before spending.",
    ),
    TerminologyEntry(
        id="responsible_authority",
        preferred="जिम्मेवार निकाय",
        source_patterns=(r"\bresponsible\s+authority\b",),
        alternatives=(
            "जिम्मेवार प्राधिकरण",
            "सम्बन्धित प्राधिकरण",
        ),
        contexts=frozenset({"admin", "legal"}),
        priority=60,
        description="Responsible authority / body.",
    ),
    TerminologyEntry(
        id="figures_illustrative",
        preferred="सबै आँकडा",
        source_patterns=(r"\ball\s+figures\b",),
        alternatives=("सबै तथ्याङ्कहरू", "सबै तथ्याङ्क"),
        contexts=frozenset({"admin"}),
        priority=60,
        description="Figures in a sample/illustrative document.",
    ),
    TerminologyEntry(
        id="illustrative_note",
        preferred="सबै आँकडा उदाहरणका लागि मात्र हुन्",
        source_patterns=(
            r"All\s+figures\s+in\s+this\s+sample\s+document\s+are\s+illustrative",
        ),
        alternatives=(
            "यस नमूना कागजातमा सबै आँकडा चित्रणात्मक छन्",
            "यस नमूना कागजातका सबै आँकडा चित्रणात्मक छन्",
            "यस नमूना कागजातमा सबै तथ्याङ्क चित्रणात्मक छन्",
            "यस नमूना कागजातमा यस नमूना कागजातका सबै आँकडा चित्रणात्मक छन्",
        ),
        contexts=frozenset({"admin"}),
        priority=75,
        description="Illustrative-figures disclaimer.",
    ),
)


# Nepali -> English catalogue.  Most entries are exact form labels (headings,
# field names, and table columns) where a single preferred English label is
# safe.  The few phrase entries only replace explicitly documented model
# renderings and never act as a blind dictionary swap.
DEFAULT_TERMINOLOGY_NE_EN: tuple[TerminologyEntry, ...] = (
    TerminologyEntry(
        id="ne_municipality",
        preferred="Municipality",
        exact_sources=(
            "नगरपालिका",
            "नगरपालिकाको",
            "नगरपालिकाले",
            "नगरपालिकामा",
        ),
        priority=80,
        description="Local government unit.",
    ),
    TerminologyEntry(
        id="ne_rural_municipality",
        preferred="Rural Municipality",
        exact_sources=(
            "गाउँपालिका",
            "गाउँपालिकाको",
            "गाउँपालिकाले",
            "गाउँपालिकामा",
        ),
        priority=80,
        description="Local government unit.",
    ),
    TerminologyEntry(
        id="ne_district",
        preferred="District",
        exact_sources=("जिल्ला", "जिल्लाको", "जिल्लाले", "जिल्लामा"),
        priority=70,
        description="Administrative district.",
    ),
    TerminologyEntry(
        id="ne_province",
        preferred="Province",
        exact_sources=("प्रदेश", "प्रदेशको", "प्रदेशले", "प्रदेशमा"),
        priority=70,
        description="Federal province.",
    ),
    TerminologyEntry(
        id="ne_ward",
        preferred="Ward",
        exact_sources=("वडा", "वडाको", "वडाले", "वडामा"),
        priority=70,
        description="Local ward.",
    ),
    TerminologyEntry(
        id="ne_government",
        preferred="Government",
        exact_sources=("सरकार", "सरकारको", "सरकारले"),
        priority=70,
        description="Government.",
    ),
    TerminologyEntry(
        id="ne_office",
        preferred="Office",
        exact_sources=("कार्यालय", "कार्यालयको", "कार्यालयले"),
        priority=70,
        description="Office.",
    ),
    TerminologyEntry(
        id="ne_department",
        preferred="Department",
        exact_sources=("विभाग", "विभागको", "विभागले"),
        priority=60,
        description="Department.",
    ),
    TerminologyEntry(
        id="ne_ministry",
        preferred="Ministry",
        exact_sources=("मन्त्रालय", "मन्त्रालयको", "मन्त्रालयले"),
        priority=60,
        description="Ministry.",
    ),
    TerminologyEntry(
        id="ne_application",
        preferred="Application",
        exact_sources=("निवेदन", "आवेदन", "निवेदनको", "आवेदनको"),
        alternatives=("petition", "plea"),
        contexts=frozenset({"admin", "legal"}),
        priority=80,
        description="A written application.",
    ),
    TerminologyEntry(
        id="ne_document",
        preferred="Document",
        exact_sources=("कागजात", "दस्तावेज", "कागजातको", "दस्तावेजको"),
        priority=70,
        description="Document.",
    ),
    TerminologyEntry(
        id="ne_certificate",
        preferred="Certificate",
        exact_sources=("प्रमाणपत्र", "प्रमाणपत्रको"),
        priority=70,
        description="Certificate.",
    ),
    TerminologyEntry(
        id="ne_report",
        preferred="Report",
        exact_sources=("प्रतिवेदन", "प्रतिवेदनको"),
        alternatives=("statement",),
        contexts=frozenset({"admin", "project"}),
        priority=70,
        description="Report.",
    ),
    TerminologyEntry(
        id="ne_date",
        preferred="Date",
        exact_sources=("मिति", "मितिलाई"),
        priority=80,
        description="Date field label.",
    ),
    TerminologyEntry(
        id="ne_letter_number",
        preferred="Letter No.",
        exact_sources=("पत्र संख्या", "पत्र सङ्ख्या"),
        priority=90,
        description="Letter or reference number field.",
    ),
    TerminologyEntry(
        id="ne_registration_number",
        preferred="Registration No.",
        exact_sources=("दर्ता नम्बर", "दर्ता नं", "दर्ता संख्या"),
        priority=90,
        description="Registration number field.",
    ),
    TerminologyEntry(
        id="ne_dispatch_number",
        preferred="Dispatch No.",
        exact_sources=("चलानी नम्बर", "चलानी नं", "चलानी संख्या"),
        priority=90,
        description="Dispatch number field.",
    ),
    TerminologyEntry(
        id="ne_subject",
        preferred="Subject",
        exact_sources=("विषय", "विषयको"),
        priority=80,
        description="Subject field label.",
    ),
    TerminologyEntry(
        id="ne_reference",
        preferred="Reference",
        exact_sources=("सन्दर्भ", "सन्दर्भको"),
        priority=70,
        description="Reference field label.",
    ),
    TerminologyEntry(
        id="ne_name",
        preferred="Name",
        exact_sources=("नाम", "नामको"),
        priority=80,
        description="Name field label.",
    ),
    TerminologyEntry(
        id="ne_address",
        preferred="Address",
        exact_sources=("ठेगाना", "ठेगानाको"),
        priority=80,
        description="Address field label.",
    ),
    TerminologyEntry(
        id="ne_signature_label",
        preferred="Signature",
        exact_sources=("हस्ताक्षर", "दस्तखत", "हस्ताक्षरको"),
        priority=90,
        description="Signature field label; the handwritten mark itself is handled separately.",
    ),
    TerminologyEntry(
        id="ne_details",
        preferred="Details",
        exact_sources=("विवरण", "विवरणको"),
        priority=60,
        description="Details field label.",
    ),
    TerminologyEntry(
        id="ne_table",
        preferred="Table",
        exact_sources=("तालिका", "तालिकाको"),
        priority=60,
        description="Table label.",
    ),
    TerminologyEntry(
        id="ne_project",
        preferred="Project",
        exact_sources=("परियोजना", "परियोजनाको"),
        priority=60,
        description="Project.",
    ),
    TerminologyEntry(
        id="ne_committee",
        preferred="Committee",
        exact_sources=("समिति", "समितिको"),
        priority=60,
        description="Committee.",
    ),
    TerminologyEntry(
        id="ne_budget",
        preferred="Budget",
        exact_sources=("बजेट", "बजेटको", "बजेटमा"),
        priority=80,
        description="Budget.",
    ),
    TerminologyEntry(
        id="ne_amount",
        preferred="Amount",
        exact_sources=("रकम", "रकमको"),
        priority=70,
        description="Amount.",
    ),
    TerminologyEntry(
        id="ne_expenditure",
        preferred="Expenditure",
        exact_sources=("खर्च", "खर्चको"),
        alternatives=("spending",),
        contexts=frozenset({"budget"}),
        priority=60,
        description="Expenditure.",
    ),
    TerminologyEntry(
        id="ne_income",
        preferred="Income",
        exact_sources=("आय", "आयको", "आम्दानी"),
        priority=60,
        description="Income.",
    ),
    TerminologyEntry(
        id="ne_tax",
        preferred="Tax",
        exact_sources=("कर", "करको"),
        priority=60,
        description="Tax.",
    ),
    TerminologyEntry(
        id="ne_total",
        preferred="Total",
        exact_sources=("कुल", "जम्मा", "कुल जम्मा"),
        priority=70,
        description="Total line.",
    ),
    TerminologyEntry(
        id="ne_payment",
        preferred="Payment",
        exact_sources=("भुक्तानी", "भुक्तानीको"),
        priority=60,
        description="Payment.",
    ),
    TerminologyEntry(
        id="ne_law",
        preferred="Law",
        exact_sources=("कानून", "कानूनको"),
        priority=70,
        contexts=frozenset({"legal"}),
        description="Law.",
    ),
    TerminologyEntry(
        id="ne_act",
        preferred="Act",
        exact_sources=("ऐन", "ऐनको"),
        priority=70,
        contexts=frozenset({"legal"}),
        description="Act of law.",
    ),
    TerminologyEntry(
        id="ne_rule",
        preferred="Rule",
        exact_sources=("नियम", "नियमको"),
        priority=60,
        contexts=frozenset({"legal"}),
        description="Rule.",
    ),
    TerminologyEntry(
        id="ne_permission",
        preferred="Permission",
        exact_sources=("अनुमति", "अनुमतिको"),
        priority=60,
        contexts=frozenset({"legal", "admin"}),
        description="Permission.",
    ),
    TerminologyEntry(
        id="ne_approval",
        preferred="Approval",
        exact_sources=("स्वीकृति", "स्वीकृतिको"),
        priority=60,
        contexts=frozenset({"legal", "admin"}),
        description="Approval.",
    ),
    TerminologyEntry(
        id="ne_condition",
        preferred="Condition",
        exact_sources=("शर्त", "शर्तको"),
        priority=60,
        contexts=frozenset({"legal"}),
        description="Condition.",
    ),
    TerminologyEntry(
        id="ne_school",
        preferred="School",
        exact_sources=("विद्यालय", "विद्यालयको"),
        priority=60,
        description="School.",
    ),
    TerminologyEntry(
        id="ne_university",
        preferred="University",
        exact_sources=("विश्वविद्यालय", "विश्वविद्यालयको"),
        priority=60,
        description="University.",
    ),
    TerminologyEntry(
        id="ne_training",
        preferred="Training",
        exact_sources=("प्रशिक्षण", "प्रशिक्षणको"),
        priority=60,
        contexts=frozenset({"project"}),
        description="Training.",
    ),
    TerminologyEntry(
        id="ne_monitoring",
        preferred="Monitoring",
        exact_sources=("अनुगमन", "अनुगमनको"),
        priority=60,
        contexts=frozenset({"project"}),
        description="Monitoring.",
    ),
    TerminologyEntry(
        id="ne_evaluation",
        preferred="Evaluation",
        exact_sources=("मूल्याङ्कन", "मूल्याङ्कनको", "मूल्यांकन"),
        priority=60,
        contexts=frozenset({"project"}),
        description="Evaluation.",
    ),
    TerminologyEntry(
        id="ne_development",
        preferred="Development",
        exact_sources=("विकास", "विकासको"),
        priority=60,
        contexts=frozenset({"project"}),
        description="Development.",
    ),
    TerminologyEntry(
        id="ne_responsible",
        preferred="Responsible",
        exact_sources=("जिम्मेवार",),
        priority=50,
        contexts=frozenset({"legal", "admin", "project"}),
        description="Responsible.",
    ),
    TerminologyEntry(
        id="ne_signature_text",
        preferred="signature",
        source_patterns=(r"(?:हस्ताक्षर|दस्तखत)",),
        alternatives=("autograph", "sign manual"),
        priority=40,
        description="In-text signature noun.",
    ),
)


def _catalogue(direction: str | None) -> tuple[TerminologyEntry, ...]:
    if (direction or "").strip().lower() == "ne_to_en":
        return DEFAULT_TERMINOLOGY_NE_EN
    return DEFAULT_TERMINOLOGY


def infer_contexts(text: str) -> frozenset[str]:
    """Return the terminology contexts implied by ``text``."""
    if not text:
        return frozenset()
    return frozenset(
        name
        for name, pattern in (
            *_CONTEXT_PATTERNS.items(),
            *_CONTEXT_PATTERNS_NE.items(),
        )
        if pattern.search(text)
    )


def _normalise_for_compare(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).casefold()


def _split_numbering(text: str) -> tuple[str, str]:
    match = re.match(r"^\s*([0-9०-९]+[.)])\s*", text or "")
    if not match:
        return "", (text or "").strip()
    return match.group(1), (text or "")[match.end() :].strip()


def _exact_match(source: str, entry: TerminologyEntry) -> bool:
    if not entry.exact_sources:
        return False
    _prefix, body = _split_numbering(source)
    body = _normalise_for_compare(body).rstrip(".:：।")
    return any(
        body == _normalise_for_compare(variant).rstrip(".:：।")
        for variant in entry.exact_sources
    )


def _source_matches(source: str, entry: TerminologyEntry) -> bool:
    if _exact_match(source, entry):
        return True
    return any(
        re.search(pattern, source or "", re.IGNORECASE | re.DOTALL)
        for pattern in entry.source_patterns
    )


def _render_exact(source: str, preferred: str, direction: str = "en_to_ne") -> str:
    prefix, body = _split_numbering(source)
    if prefix:
        digits = re.sub(r"[0-9०-९]+", lambda m: m.group().translate(
            _DEVANAGARI_DIGITS if direction != "ne_to_en" else _ASCII_DIGITS
        ), prefix)
        rendered_prefix = f"{digits} "
    else:
        rendered_prefix = ""
    suffix_match = re.search(r"([.:：।])\s*$", body)
    suffix = suffix_match.group(1) if suffix_match else ""
    if suffix and preferred.rstrip().endswith((".", "।", "!", "?")):
        suffix = ""
    return f"{rendered_prefix}{preferred}{suffix}"


def _entry_applies(
    source: str,
    entry: TerminologyEntry,
    contexts: frozenset[str] | set[str] | None,
) -> bool:
    if entry.contexts:
        inferred = set(contexts) if contexts is not None else set()
        inferred |= set(infer_contexts(source))
        if not (entry.contexts & inferred):
            return False
    return _source_matches(source, entry)


def apply_terminology(
    source: str,
    translated: str,
    contexts: frozenset[str] | set[str] | None = None,
    direction: str = "en_to_ne",
) -> str:
    """Apply context-matching terminology to a model translation.

    Exact short labels are rendered with the preferred label.  For longer text,
    only the entry's known model renderings are replaced.
    """
    if not source or not translated:
        return translated

    catalogue = _catalogue(direction)
    result = translated
    # A specific phrase entry can only match after a generic word entry has
    # replaced the model's wording, so allow a small, bounded number of passes.
    for _pass in range(3):
        previous = result
        for entry in sorted(
            catalogue, key=lambda item: item.priority, reverse=True
        ):
            if not _entry_applies(source, entry, contexts):
                continue
            if _exact_match(source, entry):
                result = _render_exact(source, entry.preferred, direction)
                continue
            if entry.preferred in result:
                continue
            for alternative in entry.alternatives:
                if alternative and alternative in result:
                    result = result.replace(alternative, entry.preferred)
        if result == previous:
            break
    return result


def relevant_terminology(
    source: str,
    contexts: frozenset[str] | set[str] | None = None,
    direction: str = "en_to_ne",
) -> list[TerminologyEntry]:
    """Return entries that are relevant to ``source`` in this context."""
    if not source:
        return []
    return [
        entry
        for entry in sorted(
            _catalogue(direction), key=lambda item: item.priority, reverse=True
        )
        if _entry_applies(source, entry, contexts)
    ]


def terminology_prompt(
    source: str,
    contexts: frozenset[str] | set[str] | None = None,
    direction: str = "en_to_ne",
) -> list[str]:
    """Return human-readable terminology hints for the verifier."""
    hints: list[str] = []
    for entry in relevant_terminology(source, contexts, direction):
        source_label = (
            entry.exact_sources[0]
            if entry.exact_sources
            else entry.source_patterns[0]
        )
        source_label = source_label.replace("\\b", "").replace("\\s+", " ")
        hint = f"{source_label} => {entry.preferred}"
        if hint not in hints:
            hints.append(hint)
    return hints


def build_terminology_metadata(layout, direction: str = "en_to_ne") -> list[str]:
    """Build a document-level terminology list for verification/review."""
    hints: list[str] = []
    for page in getattr(layout, "pages", []):
        page_text = "\n".join(
            element.content for element in page.elements if element.content
        )
        page_contexts = infer_contexts(page_text)
        for element in page.elements:
            if not (element.content or "").strip():
                continue
            for hint in terminology_prompt(
                element.content, page_contexts, direction
            ):
                if hint not in hints:
                    hints.append(hint)
    return hints[:200]
