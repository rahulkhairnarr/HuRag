"""SQLite persistence layer using aiosqlite.

Tables:
  documents      — source documents metadata + status
  chunks         — raw text segments with position info
  retrieval_notes — enriched LLM-generated notes
  ingestion_jobs  — job progress tracking
  query_history   — past queries for debugging
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import aiosqlite

from hurag.models.document import Chunk, SourceDocument
from hurag.models.note import Relationship, RetrievalNote

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_path TEXT NOT NULL,
    content_hash TEXT UNIQUE NOT NULL,
    total_chunks INTEGER DEFAULT 0,
    status TEXT DEFAULT 'pending',
    error_message TEXT,
    metadata_json TEXT DEFAULT '{}',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    char_start INTEGER DEFAULT 0,
    char_end INTEGER DEFAULT 0,
    page_number INTEGER,
    heading_path TEXT
);

CREATE TABLE IF NOT EXISTS retrieval_notes (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    chunk_index INTEGER DEFAULT 0,
    source_text TEXT DEFAULT '',
    title TEXT DEFAULT '',
    summary TEXT DEFAULT '',
    key_facts_json TEXT DEFAULT '[]',
    context_note TEXT DEFAULT '',
    concepts_json TEXT DEFAULT '[]',
    relationships_json TEXT DEFAULT '[]',
    importance_score REAL DEFAULT 0.5,
    embedding_text TEXT DEFAULT '',
    graph_node_ids_json TEXT DEFAULT '[]',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id TEXT PRIMARY KEY,
    document_id TEXT REFERENCES documents(id),
    status TEXT DEFAULT 'queued',
    progress_pct INTEGER DEFAULT 0,
    current_step TEXT DEFAULT '',
    error_message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS query_history (
    id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    context_note_ids_json TEXT DEFAULT '[]',
    answer TEXT DEFAULT '',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


class SQLiteDB:
    def __init__(self, db_path: str):
        self._path = db_path
        self._conn: Optional[aiosqlite.Connection] = None

    async def init(self) -> None:
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        self._conn = await aiosqlite.connect(self._path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.executescript(_SCHEMA)
        await self._conn.execute("PRAGMA journal_mode=WAL")
        await self._conn.execute("PRAGMA foreign_keys=ON")
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn:
            await self._conn.close()

    # ── Documents ─────────────────────────────────────────────────────────────

    async def upsert_document(self, doc: SourceDocument) -> None:
        await self._conn.execute(
            """INSERT INTO documents
               (id, title, source_type, source_path, content_hash,
                total_chunks, status, error_message, metadata_json)
               VALUES (?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET
                   title=excluded.title,
                   source_type=excluded.source_type,
                   source_path=excluded.source_path,
                   content_hash=excluded.content_hash,
                   total_chunks=excluded.total_chunks,
                   status=excluded.status,
                   error_message=excluded.error_message,
                   metadata_json=excluded.metadata_json""",
            (
                doc.id, doc.title, doc.source_type, doc.source_path,
                doc.content_hash, doc.total_chunks, doc.status,
                doc.error_message, json.dumps(doc.metadata),
            ),
        )
        await self._conn.commit()

    async def update_document_status(
        self, doc_id: str, status: str, error: Optional[str] = None
    ) -> None:
        await self._conn.execute(
            "UPDATE documents SET status=?, error_message=? WHERE id=?",
            (status, error, doc_id),
        )
        await self._conn.commit()

    async def update_document_chunk_count(self, doc_id: str, count: int) -> None:
        await self._conn.execute(
            "UPDATE documents SET total_chunks=? WHERE id=?", (count, doc_id)
        )
        await self._conn.commit()

    async def get_document(self, doc_id: str) -> Optional[SourceDocument]:
        async with self._conn.execute(
            "SELECT * FROM documents WHERE id=?", (doc_id,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_document(row) if row else None

    async def get_document_by_hash(self, content_hash: str) -> Optional[SourceDocument]:
        async with self._conn.execute(
            "SELECT * FROM documents WHERE content_hash=?", (content_hash,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_document(row) if row else None

    async def list_documents(
        self,
        status: Optional[str] = None,
        source_type: Optional[str] = None,
        offset: int = 0,
        limit: int = 50,
    ) -> List[SourceDocument]:
        clauses, params = [], []
        if status:
            clauses.append("status=?")
            params.append(status)
        if source_type:
            clauses.append("source_type=?")
            params.append(source_type)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params += [limit, offset]
        async with self._conn.execute(
            f"SELECT * FROM documents {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            params,
        ) as cur:
            return [self._row_to_document(r) for r in await cur.fetchall()]

    async def delete_document(self, doc_id: str) -> None:
        await self._conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        await self._conn.commit()

    def _row_to_document(self, row: aiosqlite.Row) -> SourceDocument:
        d = dict(row)
        d["metadata"] = json.loads(d.pop("metadata_json", "{}"))
        return SourceDocument(**d)

    # ── Chunks ────────────────────────────────────────────────────────────────

    async def insert_chunks(self, chunks: List[Chunk]) -> None:
        await self._conn.executemany(
            """INSERT OR IGNORE INTO chunks
               (id, document_id, chunk_index, text, char_start, char_end,
                page_number, heading_path)
               VALUES (?,?,?,?,?,?,?,?)""",
            [
                (
                    c.id, c.document_id, c.index, c.text,
                    c.char_start, c.char_end, c.page_number, c.heading_path,
                )
                for c in chunks
            ],
        )
        await self._conn.commit()

    async def get_chunks_for_document(self, doc_id: str) -> List[Chunk]:
        async with self._conn.execute(
            "SELECT * FROM chunks WHERE document_id=? ORDER BY chunk_index",
            (doc_id,),
        ) as cur:
            return [Chunk(**dict(r)) for r in await cur.fetchall()]

    # ── Retrieval Notes ───────────────────────────────────────────────────────

    async def upsert_note(self, note: RetrievalNote) -> None:
        await self._conn.execute(
            """INSERT OR REPLACE INTO retrieval_notes
               (id, document_id, chunk_id, chunk_index, source_text,
                title, summary, key_facts_json, context_note,
                concepts_json, relationships_json, importance_score,
                embedding_text, graph_node_ids_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                note.id, note.document_id, note.chunk_id, note.chunk_index,
                note.source_text, note.title, note.summary,
                json.dumps(note.key_facts), note.context_note,
                json.dumps(note.concepts),
                json.dumps([r.model_dump() for r in note.relationships]),
                note.importance_score, note.embedding_text,
                json.dumps(note.graph_node_ids),
            ),
        )
        await self._conn.commit()

    async def update_note_graph_nodes(self, note_id: str, node_ids: List[str]) -> None:
        await self._conn.execute(
            "UPDATE retrieval_notes SET graph_node_ids_json=? WHERE id=?",
            (json.dumps(node_ids), note_id),
        )
        await self._conn.commit()

    async def get_note(self, note_id: str) -> Optional[RetrievalNote]:
        async with self._conn.execute(
            "SELECT * FROM retrieval_notes WHERE id=?", (note_id,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_note(row) if row else None

    async def get_notes_for_document(self, doc_id: str) -> List[RetrievalNote]:
        async with self._conn.execute(
            "SELECT * FROM retrieval_notes WHERE document_id=? ORDER BY chunk_index",
            (doc_id,),
        ) as cur:
            return [self._row_to_note(r) for r in await cur.fetchall()]

    async def get_notes_by_ids(self, note_ids: List[str]) -> List[RetrievalNote]:
        if not note_ids:
            return []
        placeholders = ",".join("?" * len(note_ids))
        async with self._conn.execute(
            f"SELECT * FROM retrieval_notes WHERE id IN ({placeholders})", note_ids
        ) as cur:
            return [self._row_to_note(r) for r in await cur.fetchall()]

    def _row_to_note(self, row: aiosqlite.Row) -> RetrievalNote:
        d = dict(row)
        d["key_facts"] = json.loads(d.pop("key_facts_json", "[]"))
        d["concepts"] = json.loads(d.pop("concepts_json", "[]"))
        rels_raw = json.loads(d.pop("relationships_json", "[]"))
        d["relationships"] = [Relationship(**r) for r in rels_raw]
        d["graph_node_ids"] = json.loads(d.pop("graph_node_ids_json", "[]"))
        return RetrievalNote(**d)

    # ── Ingestion Jobs ────────────────────────────────────────────────────────

    async def create_job(self, job_id: str, doc_id: str) -> None:
        await self._conn.execute(
            "INSERT INTO ingestion_jobs (id, document_id) VALUES (?,?)",
            (job_id, doc_id),
        )
        await self._conn.commit()

    async def update_job(
        self,
        job_id: str,
        status: str,
        progress_pct: int = 0,
        current_step: str = "",
        error: Optional[str] = None,
    ) -> None:
        await self._conn.execute(
            """UPDATE ingestion_jobs SET
               status=?, progress_pct=?, current_step=?,
               error_message=?, updated_at=CURRENT_TIMESTAMP
               WHERE id=?""",
            (status, progress_pct, current_step, error, job_id),
        )
        await self._conn.commit()

    async def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        async with self._conn.execute(
            "SELECT * FROM ingestion_jobs WHERE id=?", (job_id,)
        ) as cur:
            row = await cur.fetchone()
            return dict(row) if row else None

    async def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        async with self._conn.execute(
            "SELECT * FROM ingestion_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
        ) as cur:
            return [dict(r) for r in await cur.fetchall()]

    # ── Query History ─────────────────────────────────────────────────────────

    async def save_query(
        self, query_id: str, query: str, note_ids: List[str], answer: str
    ) -> None:
        await self._conn.execute(
            "INSERT INTO query_history (id, query, context_note_ids_json, answer) VALUES (?,?,?,?)",
            (query_id, query, json.dumps(note_ids), answer),
        )
        await self._conn.commit()
