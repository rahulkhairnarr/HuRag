"""Base types for all parsers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Protocol


@dataclass
class PageBlock:
    """A contiguous block of text from a single page or section."""

    text: str
    page_number: Optional[int] = None  # PDF pages (1-indexed)
    heading_path: Optional[str] = None  # e.g. "Intro > Background"


@dataclass
class ParsedDocument:
    """Output of any parser: structured text ready for chunking."""

    raw_text: str  # full text concatenated
    blocks: List[PageBlock] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)  # title, author, url, language, …
    source_type: str = "text"  # "pdf" | "url" | "text" | "markdown" | "code"


class Parser(Protocol):
    async def parse(self, source: str) -> ParsedDocument:
        """Parse a file path or URL and return a ParsedDocument."""
        ...
