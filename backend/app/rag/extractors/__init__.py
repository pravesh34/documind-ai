"""Document extraction registry.

This module provides a unified interface for extracting text from various
document formats. Each extractor returns a list of DocumentPage objects
compatible with the existing chunking and citation pipeline.
"""

from __future__ import annotations

from typing import Callable

from app.domain import DocumentPage
from app.config import Settings

# Import text splitter and PDF extractor early to avoid circular import issues
from app.rag.extraction import split_text_into_pages, extract_pdf_pages

# Type for extractor functions
Extractor = Callable[[bytes, Settings], list[DocumentPage]]


# Explicitly register all extractors to avoid circular imports
def _register_extractors() -> None:
    """Register all extractors explicitly."""
    if _EXTRACTORS:
        return
    
    # Import and register each extractor
    from app.rag.extractors.pdf import extract as pdf_extract
    from app.rag.extractors.text import extract as text_extract
    from app.rag.extractors.docx import extract as docx_extract
    from app.rag.extractors.pptx import extract as pptx_extract
    from app.rag.extractors.xlsx import extract as xlsx_extract
    from app.rag.extractors.csv import extract as csv_extract
    from app.rag.extractors.html import extract as html_extract
    from app.rag.extractors.json import extract as json_extract
    from app.rag.extractors.epub import extract as epub_extract
    
    register_extractor("pdf", pdf_extract)
    register_extractor("text", text_extract)
    register_extractor("docx", docx_extract)
    register_extractor("pptx", pptx_extract)
    register_extractor("xlsx", xlsx_extract)
    register_extractor("csv", csv_extract)
    register_extractor("html", html_extract)
    register_extractor("json", json_extract)
    register_extractor("epub", epub_extract)


def get_extractor(file_type: str) -> Extractor:
    """Get extractor for a file type."""
    _register_extractors()
    if file_type not in _EXTRACTORS:
        raise KeyError(f"No extractor registered for type: {file_type}")
    return _EXTRACTORS[file_type]


def detect_file_type(filename: str, content_type: str | None, data: bytes) -> str:
    """Detect file type from magic bytes and filename.

    Args:
        filename: Original filename (may have misleading extension)
        content_type: MIME type from HTTP header (may be generic)
        data: Raw file bytes (at least 4 bytes)

    Returns:
        One of: pdf, docx, pptx, xlsx, csv, html, json, epub, text, unsupported

    Raises:
        AppError: 415 with a clear message if type is unsupported.
    """
    # Check magic bytes first
    if len(data) >= 4:
        header = data[:4]
        # PDF
        if header.startswith(b"%PDF"):
            return "pdf"
        # ZIP-based formats (docx, pptx, xlsx, epub)
        if header.startswith(b"PK\x03\x04") or header.startswith(b"PK\x05\x06") or header.startswith(b"PK\x07\x08"):
            # Need to inspect ZIP contents to disambiguate
            return _detect_zip_type(data)
        # Image formats - explicitly unsupported (no OCR)
        if header.startswith(b"\x89PNG\r\n\x1a\n"):  # PNG
            return "unsupported:image"
        if header.startswith(b"\xff\xd8\xff"):  # JPEG
            return "unsupported:image"
        if header.startswith(b"GIF87a") or header.startswith(b"GIF89a"):  # GIF
            return "unsupported:image"
        if header.startswith(b"RIFF") and data[8:12] == b"WEBP":  # WebP
            return "unsupported:image"
        if header.startswith(b"II\x2a\x00") or header.startswith(b"MM\x00\x2a"):  # TIFF
            return "unsupported:image"

    # Fallback: try to decode as text
    if _looks_like_text(data):
        # Check for JSON
        if _looks_like_json(data):
            return "json"
        # Check for HTML
        if _looks_like_html(data):
            return "html"
        # Check for CSV
        if _looks_like_csv(data):
            return "csv"
        return "text"

    # Check filename extension as last resort
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext in {"txt", "md", "markdown", "rst", "log", "py", "js", "ts", "tsx", "java", "c", "cpp", "go", "rs", "sql", "yaml", "yml", "toml", "ini", "sh"}:
        return "text"

    return "unsupported"


def _detect_zip_type(data: bytes) -> str:
    """Detect specific type from ZIP-based format by inspecting entries."""
    import zipfile
    import io

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = set(zf.namelist())
            # docx
            if any(n.startswith("word/") for n in names):
                return "docx"
            # pptx
            if any(n.startswith("ppt/") for n in names):
                return "pptx"
            # xlsx
            if any(n.startswith("xl/") for n in names):
                return "xlsx"
            # epub
            if "META-INF/container.xml" in names:
                return "epub"
    except zipfile.BadZipFile:
        pass
    return "unsupported"


def _looks_like_text(data: bytes) -> bool:
    """Check if bytes look like text (no NUL, valid UTF-8/16/latin-1)."""
    if b"\x00" in data[:1024]:
        return False
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            data[:1024].decode(enc)
            return True
        except UnicodeDecodeError:
            continue
    return False


def _looks_like_json(data: bytes) -> bool:
    """Quick check if data looks like JSON."""
    stripped = data.lstrip()
    return stripped.startswith(b"{") or stripped.startswith(b"[")


def _looks_like_html(data: bytes) -> bool:
    """Quick check if data looks like HTML."""
    stripped = data.lstrip().lower()
    return stripped.startswith(b"<!doctype") or stripped.startswith(b"<html") or stripped.startswith(b"<body") or stripped.startswith(b"<head") or stripped.startswith(b"<div") or stripped.startswith(b"<p")


def _looks_like_csv(data: bytes) -> bool:
    """Quick check if data looks like CSV."""
    try:
        sample = data[:2048].decode("utf-8")
        import csv
        sniffer = csv.Sniffer()
        return sniffer.has_header(sample)
    except Exception:
        return False


# Extractor registry - populated lazily
_EXTRACTORS: dict[str, Extractor] = {}


def register_extractor(file_type: str, extractor: Extractor) -> None:
    """Register an extractor for a file type."""
    _EXTRACTORS[file_type] = extractor


def get_extractor(file_type: str) -> Extractor:
    """Get extractor for a file type."""
    _register_extractors()
    if file_type not in _EXTRACTORS:
        raise KeyError(f"No extractor registered for type: {file_type}")
    return _EXTRACTORS[file_type]


def extract_pages(data: bytes, file_type: str, settings: Settings) -> list:
    """Extract pages from a document using the appropriate extractor."""
    if file_type == "unsupported":
        from app.core.errors import AppError
        raise AppError(
            415,
            "UNSUPPORTED_MEDIA_TYPE",
            "Unsupported file format. Supported: PDF, DOCX, PPTX, XLSX, CSV, HTML, JSON, EPUB, TXT/MD/RST/LOG/Source code."
        )
    if file_type.startswith("unsupported:"):
        from app.core.errors import AppError
        if file_type == "unsupported:image":
            raise AppError(
                415,
                "UNSUPPORTED_MEDIA_TYPE",
                "Images need OCR, which isn't supported yet."
            )
        from app.core.errors import AppError
        raise AppError(
            415,
            "UNSUPPORTED_MEDIA_TYPE",
            "Unsupported file format. Supported: PDF, DOCX, PPTX, XLSX, CSV, HTML, JSON, EPUB, TXT/MD/RST/LOG/Source code."
        )

    extractor = get_extractor(file_type)
    pages = extractor(data, settings)

    # Enforce max pages per document
    if len(pages) > settings.max_pages_per_document:
        from app.core.errors import AppError
        raise AppError(
            413,
            "PAYLOAD_TOO_LARGE",
            f"Document exceeds {settings.max_pages_per_document} pages limit."
        )

    return pages


__all__ = [
    "detect_file_type",
    "register_extractor",
    "get_extractor",
    "extract_pages",
    "split_text_into_pages",
    "extract_pdf_pages",
]