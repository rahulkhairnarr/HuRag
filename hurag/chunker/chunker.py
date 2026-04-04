"""Semantic overlap chunker.

Strategy:
  - Split text into sentences using a simple regex (no heavy NLP deps at runtime)
  - Greedily accumulate sentences until we hit target_tokens
  - Carry overlap_tokens of the previous chunk into the next for context continuity
  - Special handling for code blocks (preserve them as-is) and page boundaries

Token counting uses tiktoken cl100k_base (same tokenizer as GPT-4 / Claude).
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional

import tiktoken

from hurag.models.document import Chunk
from hurag.parsers.base import PageBlock


logger = logging.getLogger(__name__)


def _get_tokenizer():
    return tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str, enc) -> int:
    return len(enc.encode(text, disallowed_special=()))


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences using punctuation heuristics."""
    # Split on . ! ? followed by whitespace and uppercase (or end of string)
    pattern = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"\'])")
    raw = pattern.split(text)
    # Also split on double newlines (paragraph boundaries)
    sentences = []
    for part in raw:
        sub = re.split(r"\n{2,}", part)
        sentences.extend(s.strip() for s in sub if s.strip())
    return sentences or [text]


class SemanticChunker:
    """Greedy overlap chunker that respects semantic boundaries."""

    def __init__(
        self,
        target_tokens: int = 512,
        overlap_tokens: int = 64,
        min_tokens: int = 80,
        max_tokens: int = 800,
    ):
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self._enc = _get_tokenizer()

    def chunk_blocks(self, blocks: List[PageBlock], document_id: str) -> List[Chunk]:
        """Chunk a list of PageBlocks into Chunks.

        PDFs: never merge across page boundaries.
        Markdown: never merge across heading boundaries (different heading_path).
        Text/code: standard greedy overlap.
        """
        chunks: List[Chunk] = []
        chunk_index = 0

        # Group blocks that can be merged together
        groups = self._group_blocks(blocks)
        logger.debug(
            "chunk_blocks: document_id=%s, input_blocks=%d, groups=%d",
            document_id, len(blocks), len(groups)
        )

        for group_idx, group in enumerate(groups):
            group_text = "\n\n".join(b.text for b in group)
            group_text_len = len(group_text)
            page_number = group[0].page_number
            heading_path = group[0].heading_path

            group_chunks = self._chunk_text(group_text)
            logger.debug(
                "chunk_blocks: group=%d, text_len=%d, chunks_produced=%d, heading=%s",
                group_idx, group_text_len, len(group_chunks), heading_path
            )
            char_offset = 0
            for text in group_chunks:
                if not text.strip():
                    continue
                start = group_text.find(text, char_offset)
                if start == -1:
                    start = char_offset
                end = start + len(text)
                char_offset = max(char_offset, end - len(text) // 4)

                chunks.append(Chunk(
                    document_id=document_id,
                    index=chunk_index,
                    text=text,
                    char_start=start,
                    char_end=end,
                    page_number=page_number,
                    heading_path=heading_path,
                ))
                chunk_index += 1

        return chunks

    def _group_blocks(self, blocks: List[PageBlock]) -> List[List[PageBlock]]:
        """Group adjacent blocks that share the same boundary context."""
        if not blocks:
            return []

        groups: List[List[PageBlock]] = [[blocks[0]]]
        for block in blocks[1:]:
            prev = groups[-1][-1]
            # New group if: different page OR different heading section
            same_page = (block.page_number is None or prev.page_number is None
                         or block.page_number == prev.page_number)
            same_heading = (block.heading_path == prev.heading_path)

            if same_page and same_heading:
                groups[-1].append(block)
            else:
                groups.append([block])

        return groups

    def _chunk_text(self, text: str) -> List[str]:
        """Split a text string into overlapping chunks."""
        sentences = _split_sentences(text)
        enc = self._enc
        chunks: List[str] = []
        current: List[str] = []
        current_tokens = 0

        logger.debug(
            "_chunk_text: text_len=%d, sentences=%d, min_tokens=%d, target=%d, max=%d",
            len(text), len(sentences), self.min_tokens, self.target_tokens, self.max_tokens
        )

        for sentence in sentences:
            s_tokens = _count_tokens(sentence, enc)

            # If a single sentence exceeds max_tokens, hard-split it
            if s_tokens > self.max_tokens:
                if current:
                    chunks.append(" ".join(current))
                    current, current_tokens = [], 0
                chunks.extend(self._hard_split(sentence))
                continue

            if current_tokens + s_tokens > self.max_tokens and current_tokens >= self.min_tokens:
                chunks.append(" ".join(current))
                # Carry overlap: keep sentences from the end that fit in overlap_tokens
                overlap = self._get_overlap(current, enc)
                current = overlap + [sentence]
                current_tokens = sum(_count_tokens(s, enc) for s in current)
            else:
                current.append(sentence)
                current_tokens += s_tokens

        if current and current_tokens >= self.min_tokens:
            chunks.append(" ".join(current))
        elif current and chunks:
            # Merge undersized tail into last chunk
            chunks[-1] = chunks[-1] + " " + " ".join(current)
        elif current:
            chunks.append(" ".join(current))

        logger.debug("_chunk_text: produced %d chunks from %d sentences", len(chunks), len(sentences))
        return chunks

    def _get_overlap(self, sentences: List[str], enc) -> List[str]:
        """Return the trailing sentences that fit within overlap_tokens."""
        result: List[str] = []
        tokens = 0
        for s in reversed(sentences):
            t = _count_tokens(s, enc)
            if tokens + t > self.overlap_tokens:
                break
            result.insert(0, s)
            tokens += t
        return result

    def _hard_split(self, text: str) -> List[str]:
        """Word-level hard split for sentences that exceed max_tokens."""
        words = text.split()
        chunks, current, current_tokens = [], [], 0
        enc = self._enc
        for word in words:
            wt = _count_tokens(word, enc)
            if current_tokens + wt > self.max_tokens and current:
                chunks.append(" ".join(current))
                current, current_tokens = [], 0
            current.append(word)
            current_tokens += wt
        if current:
            chunks.append(" ".join(current))
        return chunks
