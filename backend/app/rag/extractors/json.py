"""JSON extraction - pretty print and split into pages."""

from __future__ import annotations

import json

from app.config import Settings
from app.core.errors import AppError
from app.domain import DocumentPage
from app.rag.extraction import split_text_into_pages


def extract(data: bytes, settings: Settings) -> list[DocumentPage]:
    """Extract text from JSON by pretty-printing and splitting."""
    # Try to decode
    text = None
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise AppError(
            415,
            "UNSUPPORTED_MEDIA_TYPE",
            "Could not decode JSON as text. Supported encodings: UTF-8, UTF-16, Latin-1."
        )

    # Try to parse and pretty-print
    try:
        parsed = json.loads(text)
        pretty = json.dumps(parsed, indent=2, ensure_ascii=False, sort_keys=True)
    except json.JSONDecodeError:
        # Invalid JSON - fall back to treating as plain text
        pretty = text

    # Split into pages
    pages = split_text_into_pages(pretty, max_page_chars=3000)
    for page in pages:
        page.source_type = "json"
        page.section_label = f"Page {page.page_number}"
    return pages


# Register on import
from app.rag.extractors import register_extractor
register_extractor("json", extract)