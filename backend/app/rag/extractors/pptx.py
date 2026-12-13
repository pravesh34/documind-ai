"""PPTX (PowerPoint) extraction using python-pptx."""

from __future__ import annotations

from app.config import Settings
from app.core.errors import AppError
from app.domain import DocumentPage


def extract(data: bytes, settings: Settings) -> list[DocumentPage]:
    """Extract text from a PPTX file - one page per slide."""
    try:
        from pptx import Presentation
    except ImportError as error:
        raise AppError(
            500,
            "PPTX_SUPPORT_UNAVAILABLE",
            "PPTX extraction support is not installed.",
            expose=False,
        ) from error

    try:
        import io
        prs = Presentation(io.BytesIO(data))
    except Exception as error:
        raise AppError(
            422,
            "PPTX_PARSE_FAILED",
            "The uploaded PPTX could not be parsed. It may be corrupt.",
        ) from error

    pages: list[DocumentPage] = []

    for slide_idx, slide in enumerate(prs.slides):
        if slide_idx >= settings.max_slides:
            break

        parts: list[str] = []

        # Slide title as heading
        if slide.shapes.title and slide.shapes.title.text.strip():
            parts.append(f"# Slide {slide_idx + 1}: {slide.shapes.title.text.strip()}")
        else:
            parts.append(f"# Slide {slide_idx + 1}")

        # Extract text frames
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text and (not shape.has_text_frame or shape != slide.shapes.title):
                        parts.append(text)

            # Extract tables
            if shape.has_table:
                table = shape.table
                table_lines = []
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    table_lines.append("| " + " | ".join(cells) + " |")
                if table_lines:
                    header_sep = "| " + " | ".join(["---"] * len(table.rows[0].cells)) + " |"
                    table_lines.insert(1, header_sep)
                    parts.append("\n".join(table_lines))

        # Extract speaker notes
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes_text = slide.notes_slide.notes_text_frame.text.strip()
            if notes_text:
                parts.append("\n--- Speaker Notes ---")
                parts.append(notes_text)

        page_text = "\n\n".join(parts).strip()
        pages.append(DocumentPage(
            page_number=slide_idx + 1,
            text=page_text,
            char_count=len(page_text),
            source_type="pptx",
            section_label=f"Slide {slide_idx + 1}",
        ))

    return pages if pages else [DocumentPage(page_number=1, text="", char_count=0)]


# Register on import
from app.rag.extractors import register_extractor
register_extractor("pptx", extract)