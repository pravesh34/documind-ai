"""PDF text extraction using pypdf."""

from __future__ import annotations

import io

from app.config import Settings
from app.core.errors import AppError
from app.domain import DocumentPage


def extract(data: bytes, settings: Settings) -> list[DocumentPage]:
    """Extract text pages from a PDF file."""
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise AppError(
            500,
            "PDF_SUPPORT_UNAVAILABLE",
            "PDF extraction support is not installed.",
            expose=False,
        ) from error

    try:
        reader = PdfReader(io.BytesIO(data))
        pages: list[DocumentPage] = []
        for index, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            pages.append(
                DocumentPage(
                    page_number=index + 1,
                    text=text,
                    char_count=len(text),
                    source_type="pdf",
                    section_label=f"Page {index + 1}",
                )
            )
    except Exception as error:
        raise AppError(
            422,
            "PDF_PARSE_FAILED",
            "The uploaded PDF could not be parsed. It may be encrypted or corrupt.",
        ) from error

    if not any(page.text.strip() for page in pages):
        raise AppError(
            422,
            "PDF_HAS_NO_TEXT",
            "The PDF contains no extractable text (it may be a scanned image). "
            "Run OCR first or paste the text content instead.",
        )

    return pages if pages else [DocumentPage(page_number=1, text="", char_count=0)]


# Register on import
from app.rag.extractors import register_extractor
register_extractor("pdf", extract)