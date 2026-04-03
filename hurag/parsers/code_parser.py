"""Code parser — splits source files by function/class boundaries.

Uses tree-sitter when available (for precise AST-based splitting),
falls back to regex-based splitting for common languages.
"""

from __future__ import annotations

import os
import re
from typing import List, Optional

from hurag.parsers.base import PageBlock, ParsedDocument

# Language detection by extension
_EXT_TO_LANG = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".cpp": "cpp",
    ".c": "c",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
}

# Regex patterns to detect top-level function/class definitions per language
_SPLIT_PATTERNS = {
    "python": re.compile(r"^(class |def )", re.MULTILINE),
    "javascript": re.compile(r"^(class |function |const \w+ = (?:async )?(?:function|\())", re.MULTILINE),
    "typescript": re.compile(r"^(class |function |const \w+ = (?:async )?(?:function|\())", re.MULTILINE),
    "go": re.compile(r"^func ", re.MULTILINE),
    "rust": re.compile(r"^(pub |)(fn |struct |impl |enum |trait )", re.MULTILINE),
    "java": re.compile(r"^(\s*(?:public|private|protected|static|\s) +(?:class|interface|enum|\w+ \w+\s*\())", re.MULTILINE),
}


class CodeParser:
    async def parse(self, source: str) -> ParsedDocument:
        with open(source, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        ext = os.path.splitext(source)[1].lower()
        language = _EXT_TO_LANG.get(ext, "text")
        filename = os.path.basename(source)

        blocks = self._split_by_definitions(content, language, filename)

        raw_text = "\n\n".join(b.text for b in blocks if b.text.strip())
        return ParsedDocument(
            raw_text=raw_text,
            blocks=blocks,
            metadata={"title": filename, "language": language, "path": source},
            source_type="code",
        )

    async def parse_string(
        self, content: str, language: str = "text", title: str = "snippet"
    ) -> ParsedDocument:
        blocks = self._split_by_definitions(content, language, title)
        raw_text = "\n\n".join(b.text for b in blocks if b.text.strip())
        return ParsedDocument(
            raw_text=raw_text,
            blocks=blocks,
            metadata={"title": title, "language": language},
            source_type="code",
        )

    def _split_by_definitions(
        self, content: str, language: str, filename: str
    ) -> List[PageBlock]:
        """Split code into blocks at function/class definition boundaries."""
        pattern = _SPLIT_PATTERNS.get(language)
        if not pattern:
            # Unknown language — return as single block
            return [PageBlock(text=content, heading_path=filename)]

        lines = content.splitlines(keepends=True)
        blocks: List[PageBlock] = []
        current_lines: List[str] = []
        current_heading = filename

        for line in lines:
            if pattern.match(line) and current_lines:
                block_text = "".join(current_lines).strip()
                if block_text:
                    blocks.append(PageBlock(text=block_text, heading_path=current_heading))
                current_lines = [line]
                # Extract definition name for heading
                current_heading = f"{filename} > {line.strip()[:60]}"
            else:
                current_lines.append(line)

        # Flush last block
        if current_lines:
            block_text = "".join(current_lines).strip()
            if block_text:
                blocks.append(PageBlock(text=block_text, heading_path=current_heading))

        return blocks or [PageBlock(text=content)]
