"""Plain text and markdown extraction with multiple encoding support."""

from __future__ import annotations

from app.config import Settings
from app.core.errors import AppError
from app.domain import DocumentPage
from app.rag.extraction import split_text_into_pages


# Text file extensions we handle
TEXT_EXTENSIONS = {
    "txt", "md", "markdown", "rst", "log",
    "py", "js", "ts", "tsx", "java", "c", "cpp", "h", "hpp",
    "go", "rs", "sql", "yaml", "yml", "toml", "ini", "sh", "bash", "zsh",
    "json", "xml", "csv", "html", "htm", "css", "scss", "less",
    "vue", "svelte", "jsx", "rb", "php", "pl", "pm", "swift", "kt",
    "scala", "clj", "ex", "exs", "erl", "hrl", "ml", "mli", "fs", "fsi", "fsx",
    "dart", "lua", "r", "m", "mm", "swift", "vb", "cs", "fs",
    "dockerfile", "makefile", "cmake", "gradle", "properties", "conf", "config",
}


def extract(data: bytes, settings: Settings) -> list[DocumentPage]:
    """Extract text from plain text/markdown/source code files."""
    # Try multiple encodings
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
            "Could not decode file as text. Supported encodings: UTF-8, UTF-16, Latin-1."
        )

    # Use existing text splitter
    pages = split_text_into_pages(text, max_page_chars=3000)
    for page in pages:
        page.source_type = "text"
        page.section_label = f"Page {page.page_number}"
    return pages


# Register on import
from app.rag.extractors import register_extractor
register_extractor("text", extract)