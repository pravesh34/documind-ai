"""XLSX (Excel) extraction using openpyxl."""

from __future__ import annotations

from app.config import Settings
from app.core.errors import AppError
from app.domain import DocumentPage


def extract(data: bytes, settings: Settings) -> list[DocumentPage]:
    """Extract text from an XLSX file - one page per sheet as markdown table."""
    try:
        import openpyxl
    except ImportError as error:
        raise AppError(
            500,
            "XLSX_SUPPORT_UNAVAILABLE",
            "XLSX extraction support is not installed.",
            expose=False,
        ) from error

    try:
        import io
        # read_only=True for memory efficiency, data_only=True for values not formulas
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as error:
        raise AppError(
            422,
            "XLSX_PARSE_FAILED",
            "The uploaded XLSX could not be parsed. It may be corrupt or password-protected.",
        ) from error

    pages: list[DocumentPage] = []

    for sheet_idx, sheet_name in enumerate(wb.sheetnames):
        sheet = wb[sheet_name]
        rows_data = []
        row_count = 0

        for row_idx, row in enumerate(sheet.iter_rows(values_only=True)):
            # Skip completely empty rows
            if all(cell is None or cell == "" for cell in row):
                continue

            # Convert row to list of strings
            row_str = [str(cell) if cell is not None else "" for cell in row]
            rows_data.append(row_str)
            row_count += 1

            # Check row cap
            if row_count >= settings.max_sheet_rows:
                break

        if not rows_data:
            # Empty sheet - still create a page
            page_text = f"# Sheet: {sheet_name}\n\n*(empty sheet)*"
            pages.append(DocumentPage(
                page_number=sheet_idx + 1,
                text=page_text,
                char_count=len(page_text),
                source_type="xlsx",
                section_label=f"Sheet: {sheet_name}",
            ))
            continue

        # Build markdown table
        table_lines = [f"# Sheet: {sheet_name}"]
        # Header row
        header = rows_data[0]
        table_lines.append("| " + " | ".join(header) + " |")
        table_lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        # Data rows
        for row in rows_data[1:]:
            # Pad row to match header length
            padded_row = row + [""] * (len(header) - len(row))
            table_lines.append("| " + " | ".join(padded_row[:len(header)]) + " |")

        if row_count >= settings.max_sheet_rows:
            table_lines.append(f"\n*(truncated after {settings.max_sheet_rows} rows)*")

        page_text = "\n".join(table_lines)
        pages.append(DocumentPage(
            page_number=sheet_idx + 1,
            text=page_text,
            char_count=len(page_text),
            source_type="xlsx",
            section_label=f"Sheet: {sheet_name}",
        ))

    wb.close()
    return pages if pages else [DocumentPage(page_number=1, text="", char_count=0)]


# Register on import
from app.rag.extractors import register_extractor
register_extractor("xlsx", extract)