"""CSV extraction using Python's csv module."""

from __future__ import annotations

import csv
import io

from app.config import Settings
from app.core.errors import AppError
from app.domain import DocumentPage


# Approximate rows per page for large CSVs
ROWS_PER_PAGE = 200


def extract(data: bytes, settings: Settings) -> list[DocumentPage]:
    """Extract text from a CSV file as markdown tables with pagination."""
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
            "Could not decode CSV as text. Supported encodings: UTF-8, UTF-16, Latin-1."
        )

    # Sniff delimiter
    try:
        sample = text[:4096]
        sniffer = csv.Sniffer()
        dialect = sniffer.sniff(sample, delimiters=",;\t|")
        has_header = sniffer.has_header(sample)
    except csv.Error:
        # Fallback to comma
        dialect = csv.excel
        has_header = True

    # Parse CSV
    reader = csv.reader(io.StringIO(text), dialect)
    rows = list(reader)

    if not rows:
        return [DocumentPage(page_number=1, text="# CSV Document\n\n*(empty)*", char_count=20)]

    pages: list[DocumentPage] = []

    if has_header:
        header = rows[0]
        data_rows = rows[1:]
    else:
        # Generate generic headers
        header = [f"Column {i+1}" for i in range(len(rows[0]))]
        data_rows = rows

    # Split into pages of ~200 rows each
    for page_idx in range(0, len(data_rows), ROWS_PER_PAGE):
        page_rows = data_rows[page_idx:page_idx + ROWS_PER_PAGE]
        page_num = (page_idx // ROWS_PER_PAGE) + 1

        table_lines = [f"# CSV Document (Page {page_num})"]
        table_lines.append("| " + " | ".join(header) + " |")
        table_lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        for row in page_rows:
            padded_row = row + [""] * (len(header) - len(row))
            table_lines.append("| " + " | ".join(padded_row[:len(header)]) + " |")

        if page_num > 1:
            table_lines.insert(1, f"*(continuation from page {page_num - 1})*")

        page_text = "\n".join(table_lines)
        pages.append(DocumentPage(
            page_number=page_num,
            text=page_text,
            char_count=len(page_text),
            source_type="csv",
            section_label=f"CSV Page {page_num}",
        ))

    return pages if pages else [DocumentPage(page_number=1, text="", char_count=0)]


# Register on import
from app.rag.extractors import register_extractor
register_extractor("csv", extract)