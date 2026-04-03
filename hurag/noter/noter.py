"""Note generator — calls LLM to turn raw chunks into Retrieval Notes."""

from __future__ import annotations

import json
import logging
from typing import List, Optional

from tenacity import retry, stop_after_attempt, wait_exponential

from hurag.models.document import Chunk, SourceDocument
from hurag.models.note import Relationship, RetrievalNote
from hurag.noter.prompts import NOTE_GENERATION_SYSTEM, NOTE_GENERATION_USER
from hurag.providers.base import LLMMessage, LLMProvider

logger = logging.getLogger(__name__)


class NoteGenerator:
    """Converts chunks into structured RetrievalNotes using an LLM.

    Key design: each call passes preceding_summary (the summary of the previous
    note) so the LLM understands context continuity without sending full raw text.
    This keeps token usage O(n) rather than O(n²).
    """

    def __init__(self, provider: LLMProvider):
        self._provider = provider

    async def generate_notes(
        self, chunks: List[Chunk], document: SourceDocument
    ) -> List[RetrievalNote]:
        """Generate one RetrievalNote per chunk, in order."""
        notes: List[RetrievalNote] = []
        preceding_summary = "This is the beginning of the document."

        for chunk in chunks:
            try:
                note = await self._generate_one(
                    chunk=chunk,
                    document=document,
                    preceding_summary=preceding_summary,
                )
                notes.append(note)
                preceding_summary = note.summary  # carry forward for next chunk
            except Exception as e:
                logger.warning(
                    "Note generation failed for chunk %s: %s — using fallback",
                    chunk.id,
                    e,
                )
                note = self._fallback_note(chunk, document)
                notes.append(note)
                preceding_summary = note.summary

        return notes

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def _generate_one(
        self,
        chunk: Chunk,
        document: SourceDocument,
        preceding_summary: str,
    ) -> RetrievalNote:
        prompt = NOTE_GENERATION_USER.format(
            document_title=document.title,
            source_type=document.source_type,
            preceding_summary=preceding_summary or "Start of document.",
            chunk_text=chunk.text,
        )

        response = await self._provider.complete(
            messages=[
                LLMMessage(role="system", content=NOTE_GENERATION_SYSTEM),
                LLMMessage(role="user", content=prompt),
            ],
            temperature=0.1,
            max_tokens=1024,
            response_format="json",
        )

        data = self._parse_json(response.content)
        return self._build_note(data, chunk, document)

    def _parse_json(self, content: str) -> dict:
        """Parse JSON from LLM response, with light cleanup for common mistakes."""
        content = content.strip()
        # Strip markdown code fences if present
        if content.startswith("```"):
            lines = content.splitlines()
            content = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        return json.loads(content)

    def _build_note(
        self, data: dict, chunk: Chunk, document: SourceDocument
    ) -> RetrievalNote:
        relationships = []
        for r in data.get("relationships", []):
            try:
                relationships.append(Relationship(
                    subject=str(r.get("subject", "")),
                    predicate=str(r.get("predicate", "RELATED_TO")),
                    obj=str(r.get("obj", "")),
                    confidence=float(r.get("confidence", 0.5)),
                ))
            except Exception:
                continue

        note = RetrievalNote(
            document_id=chunk.document_id,
            chunk_id=chunk.id,
            chunk_index=chunk.index,
            source_text=chunk.text,
            title=str(data.get("title", ""))[:200],
            summary=str(data.get("summary", "")),
            key_facts=[str(f)[:200] for f in data.get("key_facts", [])[:10]],
            context_note=str(data.get("context_note", ""))[:500],
            concepts=[str(c)[:100] for c in data.get("concepts", [])[:20]],
            relationships=relationships,
            importance_score=max(0.0, min(1.0, float(data.get("importance_score", 0.5)))),
        )
        note.embedding_text = note.build_embedding_text()
        return note

    def _fallback_note(self, chunk: Chunk, document: SourceDocument) -> RetrievalNote:
        """Minimal note when LLM fails — uses raw text as summary."""
        title = f"{document.title} — chunk {chunk.index + 1}"
        summary = chunk.text[:500] + ("…" if len(chunk.text) > 500 else "")
        note = RetrievalNote(
            document_id=chunk.document_id,
            chunk_id=chunk.id,
            chunk_index=chunk.index,
            source_text=chunk.text,
            title=title,
            summary=summary,
            importance_score=0.4,
        )
        note.embedding_text = note.build_embedding_text()
        return note
