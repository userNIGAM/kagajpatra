"""Conservative signature-region detection.

Signature replacement is intentionally evidence-based.  A handwritten mark
without a signature label is not safe to delete automatically because it may
be a note, date, stamp, or fingerprint.  Form fields and a signature label
combined with ink/image evidence are accepted; lower-confidence candidates are
reported for review and left untouched.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import pymupdf

_SIGNATURE_LABEL_RE = re.compile(
    r"(?i)(?:signature|signed\s+by|signatory|हस्ताक्षर|दस्तखत|सही)"
)


@dataclass
class SignatureRegion:
    id: str
    page_number: int
    bbox: tuple[float, float, float, float]
    confidence: float
    source: str
    status: str = "candidate"
    reason: str = ""
    replacement: str = "[signature]"

    def to_dict(self) -> dict:
        return asdict(self)


def _rect_tuple(rect: pymupdf.Rect) -> tuple[float, float, float, float]:
    return (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))


def _intersects(first: pymupdf.Rect, second: pymupdf.Rect) -> bool:
    return (first & second).get_area() > 1.0


def _page_ink_score(page: pymupdf.Page, rect: pymupdf.Rect) -> float:
    """Estimate non-background ink in a candidate area."""
    try:
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=rect, alpha=False)
        if not pix.width or not pix.height:
            return 0.0
        samples = pix.samples
        dark = 0
        total = pix.width * pix.height
        for index in range(0, len(samples), pix.n):
            if sum(samples[index : index + min(3, pix.n)]) / min(3, pix.n) < 175:
                dark += 1
        return dark / max(1, total)
    except Exception:
        return 0.0


def _candidate_from_label(
    page: pymupdf.Page,
    page_number: int,
    label_rect: pymupdf.Rect,
    index: int,
) -> SignatureRegion | None:
    page_rect = page.rect
    # Most forms place the signature to the right of its label.  If there is
    # no room, use the band immediately below it.
    right = pymupdf.Rect(
        label_rect.x1 + 4,
        max(0.0, label_rect.y0 - 8),
        min(page_rect.width - 4, label_rect.x1 + 220),
        min(page_rect.height, label_rect.y1 + 32),
    )
    below = pymupdf.Rect(
        max(0.0, label_rect.x0 - 4),
        label_rect.y1 + 3,
        min(page_rect.width, label_rect.x0 + 240),
        min(page_rect.height, label_rect.y1 + 85),
    )
    area = right if right.width >= 40 else below
    score = _page_ink_score(page, area)
    if score < 0.003 or score > 0.45:
        return None
    return SignatureRegion(
        id=f"p{page_number}-signature-{index}",
        page_number=page_number,
        bbox=_rect_tuple(area),
        confidence=0.90 if score < 0.25 else 0.86,
        source="label-and-ink",
        reason="Signature label with ink in the adjacent form region.",
    )


def detect_signature_regions(
    page: pymupdf.Page,
    page_number: int,
    elements: list[object] | None = None,
) -> list[SignatureRegion]:
    """Find high-confidence signature fields/regions on one page."""
    regions: list[SignatureRegion] = []

    # PDF signature widgets are the strongest available signal.  We only
    # replace the visible field area; the original upload and its metadata are
    # retained by the job service.
    try:
        for index, widget in enumerate(page.widgets() or []):
            name = str(getattr(widget, "field_name", "") or "")
            field_type = str(getattr(widget, "field_type_string", "") or "")
            if "signature" not in f"{name} {field_type}".casefold():
                continue
            rect = pymupdf.Rect(widget.rect)
            if not rect.is_empty:
                regions.append(
                    SignatureRegion(
                        id=f"p{page_number}-signature-widget-{index}",
                        page_number=page_number,
                        bbox=_rect_tuple(rect),
                        confidence=0.99,
                        source="pdf-signature-field",
                        reason="PDF signature field.",
                    )
                )
    except Exception:
        pass

    labels: list[pymupdf.Rect] = []
    for element in elements or []:
        content = str(getattr(element, "content", "") or "")
        if _SIGNATURE_LABEL_RE.search(content):
            labels.append(pymupdf.Rect(getattr(element, "bbox")))

    for index, label_rect in enumerate(labels):
        candidate = _candidate_from_label(page, page_number, label_rect, index)
        if candidate is None:
            continue
        if any(_intersects(pymupdf.Rect(item.bbox), pymupdf.Rect(candidate.bbox))
               for item in regions):
            continue
        regions.append(candidate)

    return regions
