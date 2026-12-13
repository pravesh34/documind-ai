"""DOCX (Word) document extraction using python-docx."""

from __future__ import annotations

from app.config import Settings
from app.core.errors import AppError
from app.domain import DocumentPage
from app.rag.extraction import split_text_into_pages


def extract(data: bytes, settings: Settings) -> list[DocumentPage]:
    """Extract text from a DOCX file with heading-aware page splitting."""
    try:
        import docx
    except ImportError as error:
        raise AppError(
            500,
            "DOCX_SUPPORT_UNAVAILABLE",
            "DOCX extraction support is not installed.",
            expose=False,
        ) from error

    try:
        import io
        doc = docx.Document(io.BytesIO(data))
    except Exception as error:
        raise AppError(
            422,
            "DOCX_PARSE_FAILED",
            "The uploaded DOCX could not be parsed. It may be corrupt.",
        ) from error

    # Extract text with heading markers
    parts: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        # Convert heading styles to markdown
        if para.style.name.startswith("Heading"):
            level = 1
            try:
                level = int(para.style.name.replace("Heading", "").strip() or "1")
            except ValueError:
                pass
            parts.append("#" * min(level, 6) + " " + text)
        else:
            parts.append(text)

    # Extract tables as markdown
    for table in doc.tables:
        table_lines = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            table_lines.append("| " + " | ".join(cells) + " |")
        if table_lines:
            # Add header separator
            header_sep = "| " + " | ".join(["---"] * len(table.rows[0].cells)) + " |"
            table_lines.insert(1, header_sep)
            parts.append("\n".join(table_lines))

    full_text = "\n\n".join(parts)

    # Split into pages at heading boundaries (~3000 chars)
    pages = _split_by_headings(full_text, max_chars=3000)

    return pages


def _split_by_headings(text: str, max_chars: int = 3000) -> list:
    """Split text into pages at heading boundaries."""
    from app.domain import DocumentPage
    import re

    # Split by markdown headings
    heading_pattern = r"^(#{1,6}\s+.+)$"
    sections = re.split(f"({heading_pattern})", text, flags=re.MULTILINE)

    pages: list[DocumentPage] = []
    current_page = ""
    page_num = 1

    for section in sections:
        if not section.strip():
            continue

        # Check if this is a heading
        is_heading = re.match(heading_pattern, section.strip(), re.MULTILINE)

        if current_page and len(current_page) + len(section) > max_chars and not is_heading:
            # Page is full and next section isn't a heading - split here
            pages.append(DocumentPage(
                page_number=page_num,
                text=current_page.strip(),
                char_count=len(current_page.strip()),
            ))
            page_num += 1
            current_page = section
        else:
            current_page = f"{current_page}\n\n{section}".strip() if current_page else section

    if current_page:
        pages.append(DocumentPage(
            page_number=page_num,
            text=current_page.strip(),
            char_count=len(current_page.strip()),
        ))

    for page in pages:
        page.source_type = "docx"
        if page.section_label is None:
            page.section_label = f"Page {page.page_number}"
    return pages if pages else [DocumentPage(page_number=1, text="", char_count=0, source_type="docx", section_label="Page 1")]


# Register on import
from app.rag.extractors import register_extractor
register_extractor("docx", extract)