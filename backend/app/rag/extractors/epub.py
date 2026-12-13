"""EPUB extraction using ebooklib + HTML extractor."""

from __future__ import annotations

from app.config import Settings
from app.core.errors import AppError
from app.domain import DocumentPage


def extract(data: bytes, settings: Settings) -> list[DocumentPage]:
    """Extract text from EPUB - one page per chapter/section."""
    try:
        import ebooklib
        from ebooklib import epub
    except ImportError as error:
        raise AppError(
            500,
            "EPUB_SUPPORT_UNAVAILABLE",
            "EPUB extraction support is not installed.",
            expose=False,
        ) from error

    try:
        import io
        book = epub.read_epub(io.BytesIO(data))
    except Exception as error:
        raise AppError(
            422,
            "EPUB_PARSE_FAILED",
            "The uploaded EPUB could not be parsed. It may be corrupt or DRM-protected.",
        ) from error

    pages: list[DocumentPage] = []
    page_num = 0

    # Get spine order
    spine_items = book.get_items_of_type(ebooklib.ITEM_DOCUMENT)

    for item in spine_items:
        if page_num >= settings.max_pages_per_document:
            break

        content = item.get_content()
        if not content:
            continue

        # Decode content
        try:
            html_text = content.decode("utf-8")
        except UnicodeDecodeError:
            try:
                html_text = content.decode("utf-16")
            except UnicodeDecodeError:
                html_text = content.decode("latin-1")

        # Extract text from HTML using the same logic as HTML extractor
        # We'll reuse the HTML extraction logic
        extracted = _extract_html_text(html_text)

        if not extracted.strip():
            continue

        page_num += 1
        # Add chapter title if available
        title = getattr(item, 'get_name', lambda: f"Chapter {page_num}")()
        if title and title != f"Chapter {page_num}":
            page_text = f"# {title}\n\n{extracted}"
        else:
            page_text = extracted

        pages.append(DocumentPage(
            page_number=page_num,
            text=page_text,
            char_count=len(page_text),
            source_type="epub",
            section_label=title if title and title != f"Chapter {page_num}" else f"Chapter {page_num}",
        ))

    return pages if pages else [DocumentPage(page_number=1, text="*(empty EPUB)*", char_count=15)]


def _extract_html_text(html: str) -> str:
    """Extract readable text from HTML (same logic as html.py)."""
    # Try BeautifulSoup first
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")

        REMOVE_TAGS = {"script", "style", "nav", "header", "footer", "aside", "noscript", "iframe", "svg"}

        for tag in soup(REMOVE_TAGS):
            tag.decompose()

        def process_element(el):
            if el.name is None:
                return str(el)

            if el.name in REMOVE_TAGS:
                return ""

            if el.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                level = int(el.name[1])
                return f"{'#' * level} {el.get_text().strip()}\n\n"

            if el.name in {"p", "div", "section", "article", "blockquote", "pre"}:
                text = "".join(process_element(child) for child in el.contents)
                return f"{text.strip()}\n\n"

            if el.name == "li":
                text = "".join(process_element(child) for child in el.contents)
                return f"- {text.strip()}\n"

            if el.name == "a":
                href = el.get('href', '')
                if href:
                    return f"[{el.get_text()}]({href})"
                return el.get_text()

            if el.name in {"br"}:
                return "\n"

            return "".join(process_element(child) for child in el.contents)

        body = soup.body or soup
        text = process_element(body)

        import re
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    except ImportError:
        # Fallback to stdlib
        from html.parser import HTMLParser

        class HTMLTextExtractor(HTMLParser):
            def __init__(self):
                super().__init__()
                self.result = []
                self.ignore = 0

            def handle_starttag(self, tag, attrs):
                if tag in {"script", "style", "nav", "header", "footer", "aside", "noscript", "iframe", "svg"}:
                    self.ignore += 1
                    return
                if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                    level = int(tag[1])
                    self.result.append(f"{'#' * level} ")
                elif tag in {"p", "div", "section", "article", "blockquote"}:
                    self.result.append("\n\n")
                elif tag == "li":
                    self.result.append("- ")
                elif tag == "br":
                    self.result.append("\n")
                elif tag == "a":
                    href = dict(attrs).get("href", "")
                    if href:
                        self.result.append(f"[{href}] ")

            def handle_endtag(self, tag):
                if tag in {"p", "div", "section", "article", "blockquote"}:
                    self.result.append("\n\n")

            def handle_data(self, data):
                if self.ignore == 0 and data.strip():
                    self.result.append(data)

        parser = HTMLTextExtractor()
        parser.feed(html)
        text = "".join(parser.result)

        import re
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


# Register on import
from app.rag.extractors import register_extractor
register_extractor("epub", extract)