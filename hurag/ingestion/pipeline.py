"""Ingestion pipeline — the heart of HuRag.

Steps (each updates job progress):
  0. Dedup          — SHA-256 check against existing documents
  1. Parse          — route to PDF / URL / text / code parser
  2. Chunk          — semantic overlap chunking
  3. Generate Notes — LLM turns each chunk into a RetrievalNote
  4. Embed          — batch embed note.embedding_text via embedder
  5. Build Graph    — extract concepts/entities → knowledge graph
  6. Finalise       — mark document done

Progress is written to ingestion_jobs at each step so the frontend can
show a live progress bar.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import uuid
from typing import Any, Optional

from hurag.chunker.chunker import SemanticChunker
from hurag.config import Settings
from hurag.db.graph_store import GraphStore
from hurag.db.sqlite import SQLiteDB
from hurag.db.vector_store import VectorStore
from hurag.graph.builder import GraphBuilder
from hurag.models.document import SourceDocument
from hurag.noter.noter import NoteGenerator
from hurag.parsers.code_parser import CodeParser
from hurag.parsers.pdf_parser import PDFParser
from hurag.parsers.text_parser import TextParser
from hurag.parsers.url_parser import URLParser
from hurag.providers.base import LLMProvider

logger = logging.getLogger(__name__)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class IngestPipeline:
    def __init__(
        self,
        settings: Settings,
        db: SQLiteDB,
        vector_store: VectorStore,
        graph_store: GraphStore,
        llm_provider: LLMProvider,
        embedder: Any,
    ):
        self._settings = settings
        self._db = db
        self._vs = vector_store
        self._gs = graph_store
        self._llm = llm_provider
        self._embedder = embedder
        self._chunker = SemanticChunker(
            target_tokens=settings.chunk_target_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            min_tokens=settings.chunk_min_tokens,
            max_tokens=settings.chunk_max_tokens,
        )
        self._noter = NoteGenerator(llm_provider)
        self._graph_builder = GraphBuilder(graph_store)

    # ── Public entry points ───────────────────────────────────────────────────

    async def ingest_file(
        self, file_content: bytes, filename: str, title: Optional[str] = None
    ) -> dict:
        """Ingest a file from raw bytes. Returns {job_id, document_id}."""
        ext = os.path.splitext(filename)[1].lower()
        source_type = self._detect_type_from_ext(ext)

        # Write to temp file for parsers that need a path
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(file_content)
            tmp_path = tmp.name

        try:
            return await self._run(
                source=tmp_path,
                source_type=source_type,
                content_bytes=file_content,
                title=title or filename,
                source_path=filename,
            )
        finally:
            os.unlink(tmp_path)

    async def ingest_url(self, url: str, title: Optional[str] = None) -> dict:
        """Ingest a web page by URL."""
        content_bytes = url.encode()
        return await self._run(
            source=url,
            source_type="url",
            content_bytes=content_bytes,
            title=title or url,
            source_path=url,
        )

    async def ingest_text(
        self,
        content: str,
        title: str,
        source_type: str = "text",
        language: Optional[str] = None,
    ) -> dict:
        """Ingest raw text or code content."""
        content_bytes = content.encode()
        return await self._run(
            source=content,
            source_type=source_type,
            content_bytes=content_bytes,
            title=title,
            source_path=f"text://{title}",
            extra={"language": language},
        )

    # ── Core pipeline ─────────────────────────────────────────────────────────

    async def _run(
        self,
        source: str,
        source_type: str,
        content_bytes: bytes,
        title: str,
        source_path: str,
        extra: Optional[dict] = None,
    ) -> dict:
        job_id = str(uuid.uuid4())
        content_hash = _sha256(content_bytes)

        # ── Step 0: Dedup ─────────────────────────────────────────────────────
        existing = await self._db.get_document_by_hash(content_hash)
        if existing and existing.status == "done":
            logger.info("Document already indexed: %s", existing.id)
            return {"job_id": None, "document_id": existing.id, "status": "already_indexed"}

        # Create or reuse document record (same content_hash = same document)
        if existing:
            doc = existing
            doc.title = title
            doc.source_type = source_type
            doc.source_path = source_path
            doc.status = "pending"
            doc.error_message = None
        else:
            doc = SourceDocument(
                title=title,
                source_type=source_type,
                source_path=source_path,
                content_hash=content_hash,
                status="pending",
            )
        await self._db.upsert_document(doc)
        await self._db.create_job(job_id, doc.id)
        await self._db.update_job(job_id, "running", 0, "parsing")

        try:
            # ── Step 1: Parse ─────────────────────────────────────────────────
            parsed = await self._parse(source, source_type, title, extra)
            doc.metadata = parsed.metadata
            
            # Validate parsed content is not empty
            raw_text_length = len(parsed.raw_text or "")
            num_blocks = len(parsed.blocks or [])
            logger.info(
                "Parsed document: text_len=%d blocks=%d source_type=%s",
                raw_text_length, num_blocks, source_type
            )
            
            if raw_text_length < 100:
                logger.warning(
                    "Parsed content is very short (%d chars). Source type: %s, URL: %s",
                    raw_text_length, source_type, source_path
                )
            
            doc.status = "chunking"
            await self._db.upsert_document(doc)
            await self._db.update_job(job_id, "running", 5, "chunking")

            # ── Step 2: Chunk ─────────────────────────────────────────────────
            chunks = self._chunker.chunk_blocks(parsed.blocks, doc.id)
            if not chunks:
                raise ValueError(
                    f"No chunks produced from document (text_len={raw_text_length}, "
                    f"blocks={num_blocks}, source_type={source_type}). "
                    f"First 500 chars: {parsed.raw_text[:500] if parsed.raw_text else 'EMPTY'}"
                )

            await self._db.insert_chunks(chunks)
            await self._db.update_document_chunk_count(doc.id, len(chunks))
            doc.total_chunks = len(chunks)
            await self._db.update_job(job_id, "running", 10, "generating notes")

            # ── Step 3: Generate Notes ─────────────────────────────────────────
            doc.status = "noting"
            await self._db.update_document_status(doc.id, "noting")

            notes = await self._noter.generate_notes(chunks, doc)
            for note in notes:
                await self._db.upsert_note(note)

            pct_after_notes = 70
            await self._db.update_job(job_id, "running", pct_after_notes, "embedding")

            # ── Step 4: Embed ─────────────────────────────────────────────────
            doc.status = "indexing"
            await self._db.update_document_status(doc.id, "indexing")

            embedding_texts = [n.embedding_text for n in notes]
            embeddings = self._embedder.embed(embedding_texts)

            self._vs.upsert(
                note_ids=[n.id for n in notes],
                embeddings=embeddings,
                documents=embedding_texts,
                metadatas=[{
                    "document_id": n.document_id,
                    "chunk_index": n.chunk_index,
                    "importance_score": n.importance_score,
                    "source_type": source_type,
                } for n in notes],
            )
            await self._db.update_job(job_id, "running", 85, "building graph")

            # ── Step 5: Build Graph ────────────────────────────────────────────
            for note in notes:
                node_ids = self._graph_builder.integrate_note(note)
                note.graph_node_ids = node_ids
                await self._db.update_note_graph_nodes(note.id, node_ids)

            self._gs.save()
            await self._db.update_job(job_id, "running", 95, "finalising")

            # ── Step 6: Finalise ──────────────────────────────────────────────
            await self._db.update_document_status(doc.id, "done")
            await self._db.update_job(job_id, "done", 100, "done")
            logger.info("Ingestion complete: doc=%s notes=%d", doc.id, len(notes))

        except Exception as e:
            logger.exception("Ingestion failed for %s", doc.id)
            await self._db.update_document_status(doc.id, "error", str(e))
            await self._db.update_job(job_id, "error", 0, "failed", str(e))
            raise

        return {"job_id": job_id, "document_id": doc.id, "status": "done"}

    async def _parse(self, source: str, source_type: str, title: str, extra: Optional[dict]):
        if source_type == "pdf":
            return await PDFParser().parse(source)
        elif source_type == "url":
            return await URLParser().parse(source)
        elif source_type in ("text", "markdown"):
            if os.path.exists(source):
                return await TextParser().parse(source)
            else:
                return await TextParser().parse_string(source, title=title, source_type=source_type)
        elif source_type == "code":
            language = (extra or {}).get("language", "text")
            if os.path.exists(source):
                return await CodeParser().parse(source)
            else:
                return await CodeParser().parse_string(source, language=language, title=title)
        else:
            # Fallback: treat as plain text
            return await TextParser().parse_string(source, title=title, source_type="text")

    def _detect_type_from_ext(self, ext: str) -> str:
        if ext == ".pdf":
            return "pdf"
        if ext in (".md", ".markdown", ".mdx"):
            return "markdown"
        code_exts = {
            ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs",
            ".java", ".cpp", ".c", ".cs", ".rb", ".php", ".swift",
            ".kt", ".scala", ".sh", ".yaml", ".yml", ".json", ".toml",
        }
        if ext in code_exts:
            return "code"
        return "text"

    async def delete_document(self, doc_id: str) -> None:
        """Remove document, its notes, embeddings, and graph nodes."""
        self._vs.delete_by_document(doc_id)
        self._gs.remove_document_nodes(doc_id)
        self._gs.save()
        await self._db.delete_document(doc_id)  # cascades to chunks + notes
