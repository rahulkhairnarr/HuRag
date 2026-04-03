"""Plain text and Markdown parser."""

from __future__ import annotations

import os
import re
from typing import List, Optional

from hurag.parsers.base import PageBlock, ParsedDocument


class TextParser:
    """Parses plain text (.txt) and Markdown (.md) files.

    For Markdown: splits into sections at heading boundaries (##) so chunks
    never span across H2 sections, preserving document structure.
    """

    async def parse(self, source: str) -> ParsedDocument:
        """source is a file path."""
        with open(source, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        ext = os.path.splitext(source)[1].lower()
        is_markdown = ext in (".md", ".markdown", ".mdx")
        source_type = "markdown" if is_markdown else "text"

        if is_markdown:
            blocks = self._split_markdown(content)
        else:
            blocks = [PageBlock(text=content.strip())]

        raw_text = "\n\n".join(b.text for b in blocks if b.text.strip())
        return ParsedDocument(
            raw_text=raw_text,
            blocks=blocks,
            metadata={"title": os.path.basename(source), "path": source},
            source_type=source_type,
        )

    async def parse_string(
        self, content: str, title: str = "Untitled", source_type: str = "text"
    ) -> ParsedDocument:
        """Parse raw text/markdown content directly (no file path needed)."""
        is_markdown = source_type in ("markdown", "md")
        if is_markdown:
            blocks = self._split_markdown(content)
        else:
            blocks = [PageBlock(text=content.strip())]

        raw_text = "\n\n".join(b.text for b in blocks if b.text.strip())
        return ParsedDocument(
            raw_text=raw_text,
            blocks=blocks,
            metadata={"title": title},
            source_type=source_type,
        )

    def _split_markdown(self, content: str) -> List[PageBlock]:
        """Split Markdown into sections at H2 (##) boundaries."""
        # Match ## headings (and above) as section delimiters
        pattern = re.compile(r"^(#{1,2}\s+.+)$", re.MULTILINE)
        positions = [(m.start(), m.group(1)) for m in pattern.finditer(content)]

        if not positions:
            return [PageBlock(text=content.strip())]

        blocks: List[PageBlock] = []
        heading_stack: List[str] = []

        for i, (start, heading) in enumerate(positions):
            end = positions[i + 1][0] if i + 1 < len(positions) else len(content)
            section_text = content[start:end].strip()
            if not section_text:
                continue

            level = len(heading) - len(heading.lstrip("#"))
            heading_text = heading.lstrip("#").strip()

            if level == 1:
                heading_stack = [heading_text]
            else:
                heading_stack = heading_stack[:1] + [heading_text]

            path = " > ".join(heading_stack)
            blocks.append(PageBlock(text=section_text, heading_path=path))

        # Prepend any content before the first heading
        if positions[0][0] > 0:
            preamble = content[: positions[0][0]].strip()
            if preamble:
                blocks.insert(0, PageBlock(text=preamble))

        return blocks
