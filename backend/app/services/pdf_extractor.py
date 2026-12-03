"""PDF validation and page-by-page text extraction using PyMuPDF.

The extractor works entirely in memory.  Uploaded files are never written to
disk, which keeps the API stateless and avoids accumulating user documents.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

import pymupdf

from app.config import get_settings

logger = logging.getLogger(__name__)


class PDFExtractionError(Exception):
    """Base class for errors that can be shown to the API client."""

    code = "invalid_pdf"

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        if code:
            self.code = code


class PDFTooLargeError(PDFExtractionError):
    code = "file_too_large"


class InvalidPDFError(PDFExtractionError):
    code = "invalid_pdf"


class EncryptedPDFError(PDFExtractionError):
    code = "encrypted_pdf"


@dataclass
class ExtractedPage:
    page_number: int
    text: str
    requires_ocr: bool
    char_count: int
    extraction_error: str | None = None


@dataclass
class ExtractedDocument:
    filename: str
    total_pages: int
    pages: list[ExtractedPage] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def extracted_text(self) -> str:
        """Combined selectable text, preserving page/paragraph boundaries."""
        return "\n\n".join(page.text for page in self.pages if page.text.strip())

    @property
    def pages_with_text(self) -> int:
        return sum(1 for page in self.pages if page.text.strip())

    @property
    def pages_requiring_ocr(self) -> int:
        return sum(1 for page in self.pages if page.requires_ocr)

    @property
    def requires_ocr_pages(self) -> list[int]:
        return [page.page_number for page in self.pages if page.requires_ocr]


def safe_filename(filename: str | None) -> str:
    """Return a display-only basename; never use this as a filesystem path."""
    if not filename:
        return "document.pdf"
    return os.path.basename(filename.replace("\\", "/")) or "document.pdf"


def validate_pdf_upload(filename: str | None, content: bytes) -> None:
    """Validate extension, size, and the PDF magic header before parsing."""
    safe_name = safe_filename(filename)
    if not safe_name.lower().endswith(".pdf"):
        raise InvalidPDFError(
            "Unsupported file type. Please upload a PDF file with a .pdf extension."
        )

    settings = get_settings()
    if not content:
        raise InvalidPDFError("The uploaded file is empty.")

    if len(content) > settings.max_pdf_bytes:
        raise PDFTooLargeError(
            f"File too large. Maximum allowed size is {settings.max_pdf_mb:.0f} MB."
        )

    # The PDF specification allows the header to appear within the first 1024
    # bytes (some producers add a small prefix).  Looking there catches renamed
    # non-PDF files without relying on the extension alone.
    if b"%PDF-" not in content[:1024]:
        raise InvalidPDFError(
            "The uploaded file is not a valid PDF. Its content does not contain a PDF header."
        )


def extract_pdf(content: bytes, filename: str | None = None) -> ExtractedDocument:
    """Extract selectable text from a PDF held in memory.

    Encrypted PDFs, corrupt files, and PDFs with zero pages raise a
    :class:`PDFExtractionError`.  Pages with no selectable text are returned
    with ``requires_ocr=True`` so callers never imply that scanned content was
    extracted.
    """
    validate_pdf_upload(filename, content)

    display_name = safe_filename(filename)
    try:
        document = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several undocumented types.
        logger.warning("Failed to open PDF %s: %s", display_name, exc)
        raise InvalidPDFError(
            "Could not open the PDF. The file may be corrupt or have an unsupported structure."
        ) from exc

    try:
        if document.needs_pass:
            raise EncryptedPDFError(
                "This PDF is password-protected. Please remove the password and upload it again."
            )

        total_pages = document.page_count
        if total_pages <= 0:
            raise InvalidPDFError("The PDF does not contain any pages.")

        pages: list[ExtractedPage] = []
        warnings: list[str] = []

        for index in range(total_pages):
            page_number = index + 1
            extraction_error: str | None = None
            text = ""
            try:
                page = document.load_page(index)
                text = page.get_text("text")
                # Normalise line endings but do not reflow or "fix" the text.
                text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
            except Exception as exc:
                extraction_error = f"Could not extract text from page {page_number}: {exc}"
                warnings.append(extraction_error)
                logger.warning(extraction_error)

            requires_ocr = not bool(text.strip())
            if requires_ocr and extraction_error is None:
                warnings.append(
                    f"Page {page_number} has no selectable text and requires OCR."
                )

            pages.append(
                ExtractedPage(
                    page_number=page_number,
                    text=text,
                    requires_ocr=requires_ocr,
                    char_count=len(text),
                    extraction_error=extraction_error,
                )
            )

        if all(page.requires_ocr for page in pages):
            warnings.append(
                "No selectable text was found in this PDF. It may be scanned or "
                "image-based; OCR is required before translation."
            )

        return ExtractedDocument(
            filename=display_name,
            total_pages=total_pages,
            pages=pages,
            warnings=warnings,
        )
    finally:
        document.close()
