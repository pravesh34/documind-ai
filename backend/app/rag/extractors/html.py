"""HTML extraction using BeautifulSoup or stdlib html.parser."""

from __future__ import annotations

from app.config import Settings
from app.core.errors import AppError
from app.domain import DocumentPage
from app.rag.extraction import split_text_into_pages


# Tags to remove completely (including their content)
REMOVE_TAGS = {"script", "style", "nav", "header", "footer", "aside", "noscript", "iframe", "svg"}

# Tags that imply a heading
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}

# Block-level tags that should add spacing
BLOCK_TAGS = {
    "p", "div", "section", "article", "main", "blockquote", "pre",
    "ul", "ol", "li", "table", "thead", "tbody", "tr", "th", "td",
    "dl", "dt", "dd", "form", "fieldset", "legend", "address",
}

# Tags to convert to markdown
MARKDOWN_TAGS = {
    "h1": "# ",
    "h2": "## ",
    "h3": "### ",
    "h4": "#### ",
    "h5": "##### ",
    "h6": "###### ",
    "b": "**",
    "strong": "**",
    "i": "*",
    "em": "*",
    "code": "`",
    "a": lambda el: f"[{el.get_text()}]({el.get('href', '')})" if el.get('href') else el.get_text(),
}


def _extract_with_bs4(html: str) -> str:
    """Extract readable text using BeautifulSoup."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")

    # Remove unwanted tags
    for tag in soup(REMOVE_TAGS):
        tag.decompose()

    # Process elements
    def process_element(el) -> str:
        if el.name is None:  # NavigableString
            return str(el)

        if el.name in REMOVE_TAGS:
            return ""

        if el.name in MARKDOWN_TAGS:
            prefix = MARKDOWN_TAGS[el.name]
            if callable(prefix):
                return prefix(el)
            text = "".join(process_element(child) for child in el.contents)
            return f"{prefix}{text}" if prefix else text

        if el.name in BLOCK_TAGS:
            parts = [process_element(child) for child in el.contents]
            inner = "".join(parts).strip()
            if not inner:
                return ""
            if el.name in {"li"}:
                return f"- {inner}\n"
            if el.name in {"p", "div", "section", "article", "blockquote", "pre"}:
                return f"{inner}\n\n"
            if el.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                level = int(el.name[1])
                return f"{'#' * level} {inner}\n\n"
            return inner

        # Default: process children
        return "".join(process_element(child) for child in el.contents)

    body = soup.body or soup
    text = process_element(body)

    # Clean up excessive newlines
    import re
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_with_stdlib(html: str) -> str:
    """Fallback HTML extraction using stdlib html.parser."""
    from html.parser import HTMLParser

    class HTMLTextExtractor(HTMLParser):
        def __init__(self):
            super().__init__()
            self.result = []
            self.ignore = 0
            self.in_block = False

        def handle_starttag(self, tag, attrs):
            if tag in REMOVE_TAGS:
                self.ignore += 1
                return
            if tag in HEADING_TAGS:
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
            if tag in REMOVE_TAGS:
                self.ignore = max(0, self.ignore - 1)
            elif tag in {"p", "div", "section", "article", "blockquote"}:
                self.result.append("\n\n")

        def handle_data(self, data):
            if self.ignore == 0 and data.strip():
                self.result.append(data)

    parser = HTMLTextExtractor()
    parser.feed(html)
    text = "".join(parser.result)

    # Clean up
    import re
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract(data: bytes, settings: Settings) -> list[DocumentPage]:
    """Extract readable text from HTML."""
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
            "Could not decode HTML as text. Supported encodings: UTF-8, UTF-16, Latin-1."
        )

    # Try BeautifulSoup first, fall back to stdlib
    try:
        extracted = _extract_with_bs4(text)
    except ImportError:
        extracted = _extract_with_stdlib(text)

    if not extracted.strip():
        return [DocumentPage(page_number=1, text="*(empty HTML document)*", char_count=20)]

    # Split into pages
    pages = split_text_into_pages(extracted, max_page_chars=3000)
    for page in pages:
        page.source_type = "html"
        page.section_label = f"Page {page.page_number}"
    return pages


# Register on import
from app.rag.extractors import register_extractor
register_extractor("html", extract)