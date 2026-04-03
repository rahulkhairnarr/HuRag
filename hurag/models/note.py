"""Retrieval Note — the core innovation: LLM-generated structured summaries
that replace raw text chunks as the unit of semantic retrieval.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class Relationship(BaseModel):
    """A directed semantic relationship between two concepts."""

    subject: str
    # IS_A | PART_OF | CAUSES | CONTRASTS_WITH | RELATED_TO | ENABLES | PRECEDES
    predicate: str
    obj: str  # avoids Python builtin name clash
    confidence: float = 1.0  # 0.0 – 1.0


class RetrievalNote(BaseModel):
    """The enriched knowledge unit stored and retrieved instead of raw chunks.

    embedding_text = title + "\\n" + summary + "\\n" + key_facts joined
    This is what gets embedded — semantically dense, not raw prose.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))

    # ── Provenance ────────────────────────────────────────────────────────────
    document_id: str
    chunk_id: str
    chunk_index: int
    source_text: str  # original chunk text (stored for context, not embedded)

    # ── LLM-generated fields ──────────────────────────────────────────────────
    title: str = ""  # one-line concept heading (5-10 words)
    summary: str = ""  # 2-3 sentence essence
    key_facts: List[str] = Field(default_factory=list)  # 3-8 facts, ≤20 words each
    context_note: str = ""  # how this chunk connects to surrounding content
    concepts: List[str] = Field(default_factory=list)  # entities, technical terms
    relationships: List[Relationship] = Field(default_factory=list)
    importance_score: float = 0.5  # 0.0 trivial → 1.0 core concept

    # ── Derived ───────────────────────────────────────────────────────────────
    embedding_text: str = ""  # assembled from title + summary + key_facts

    # ── Graph linkage (populated after graph update step) ─────────────────────
    graph_node_ids: List[str] = Field(default_factory=list)

    created_at: datetime = Field(default_factory=datetime.utcnow)

    def build_embedding_text(self) -> str:
        """Assemble the text that will be embedded for this note."""
        parts = [self.title, self.summary] + self.key_facts
        return "\n".join(p for p in parts if p)
