"""PDF parser — PyMuPDF primary, pdfplumber fallback for table-heavy PDFs."""

from __future__ import annotations

import asyncio
import os
from typing import List

from hurag.parsers.base import PageBlock, ParsedDocument


class PDFParser:
    async def parse(self, source: str) -> ParsedDocument:
        """Parse a PDF file path. Returns per-page blocks."""
        return await asyncio.to_thread(self._parse_sync, source)

    def _parse_sync(self, path: str) -> ParsedDocument:
        blocks: List[PageBlock] = []
        metadata: dict = {}

        try:
            blocks, metadata = self._parse_pymupdf(path)
        except Exception:
            try:
                blocks, metadata = self._parse_pdfplumber(path)
            except Exception as e:
                raise RuntimeError(f"Could not parse PDF {path}: {e}") from e

        raw_text = "\n\n".join(b.text for b in blocks if b.text.strip())
        return ParsedDocument(
            raw_text=raw_text,
            blocks=blocks,
            metadata=metadata,
            source_type="pdf",
        )

    def _parse_pymupdf(self, path: str):
        import fitz  # PyMuPDF

        doc = fitz.open(path)
        metadata = {
            "title": doc.metadata.get("title") or os.path.basename(path),
            "author": doc.metadata.get("author", ""),
            "page_count": doc.page_count,
        }
        blocks = []
        for page in doc:
            text = page.get_text("text").strip()
            if text:
                blocks.append(PageBlock(text=text, page_number=page.number + 1))
        doc.close()
        return blocks, metadata

    def _parse_pdfplumber(self, path: str):
        import pdfplumber

        blocks = []
        metadata = {"title": os.path.basename(path)}
        with pdfplumber.open(path) as pdf:
            metadata["page_count"] = len(pdf.pages)
            for i, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""
                if text.strip():
                    blocks.append(PageBlock(text=text.strip(), page_number=i))
        return blocks, metadata
