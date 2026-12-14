"""Detect and extract supported document formats."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Callable

from app.config import Settings
from app.core.errors import AppError
from app.domain import DocumentPage
from app.rag.extractors import csv, docx, epub, html, json, pdf, pptx, text, xlsx

Extractor = Callable[[bytes, Settings], list[DocumentPage]]

_EXTRACTORS: dict[str, Extractor] = {
    module.__name__.rsplit(".", 1)[-1]: module.extract
    for module in (csv, docx, epub, html, json, pdf, pptx, text, xlsx)
}
_STRUCTURED_EXTENSIONS = {"csv": "csv", "json": "json", "html": "html", "htm": "html"}
_IMAGE_SIGNATURES = (
    b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"\xff\xd8\xff",
    b"II\x2a\x00", b"MM\x00\x2a",
)


def detect_file_type(filename: str, content_type: str | None, data: bytes) -> str:
    """Prefer signatures for binary formats and use filename hints for text formats."""
    if data.startswith(b"%PDF"):
        return "pdf"
    if data.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        return _detect_zip_type(data)
    mime = (content_type or "").split(";", 1)[0].strip().lower()
    if (
        mime.startswith("image/")
        or data.startswith(_IMAGE_SIGNATURES)
        or (data.startswith(b"RIFF") and data[8:12] == b"WEBP")
    ):
        return "unsupported:image"

    # UTF-16 needs a BOM to distinguish it from binary files containing NUL bytes.
    sample = data[:4096]
    if sample.startswith((b"\xff\xfe", b"\xfe\xff")):
        decoded = sample.decode("utf-16", errors="replace")
    else:
        decoded = sample.decode("latin-1")
    if any(ord(c) < 32 and c not in "\t\n\r\f" or ord(c) == 127 for c in decoded):
        return "unsupported"

    ext = filename.lower().rsplit(".", 1)[-1]
    if ext in {"pdf", "docx", "pptx", "xlsx", "epub"}:
        return "unsupported"
    if ext in _STRUCTURED_EXTENSIONS:
        return _STRUCTURED_EXTENSIONS[ext]
    if ext in text.TEXT_EXTENSIONS:
        return "text"
    return {"text/csv": "csv", "application/json": "json", "text/html": "html"}.get(
        mime, "text"
    )


def _detect_zip_type(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
    except zipfile.BadZipFile:
        return "unsupported"
    for entry, kind in (
        ("word/document.xml", "docx"),
        ("ppt/presentation.xml", "pptx"),
        ("xl/workbook.xml", "xlsx"),
        ("META-INF/container.xml", "epub"),
    ):
        if entry in names:
            return kind
    return "unsupported"


def extract_pages(data: bytes, file_type: str, settings: Settings) -> list[DocumentPage]:
    if file_type == "unsupported:image":
        raise AppError(415, "UNSUPPORTED_MEDIA_TYPE", "Images need OCR, which isn't supported yet.")
    if file_type not in _EXTRACTORS:
        raise AppError(
            415, "UNSUPPORTED_MEDIA_TYPE",
            "Supported uploads include PDF, DOCX, PPTX, XLSX, CSV, HTML, JSON, EPUB and text.",
        )
    pages = _EXTRACTORS[file_type](data, settings)
    if len(pages) > settings.max_pages_per_document:
        raise AppError(
            413, "PAYLOAD_TOO_LARGE",
            f"Document exceeds {settings.max_pages_per_document} pages limit.",
        )
    return pages
