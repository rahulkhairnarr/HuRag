"""ChromaDB vector store wrapper for note embeddings."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings


class VectorStore:
    """Wraps ChromaDB for storing and querying note embeddings.

    All notes live in a single collection called "notes".
    Metadata fields stored per embedding:
      document_id, chunk_index, importance_score, source_type
    """

    COLLECTION_NAME = "notes"

    def __init__(self, persist_dir: str):
        self._dir = persist_dir
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None

    def init(self) -> None:
        os.makedirs(self._dir, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=self._dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self,
        note_ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[dict],
    ) -> None:
        self._collection.upsert(
            ids=note_ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def query(
        self,
        query_embedding: List[float],
        n_results: int = 20,
        where: Optional[dict] = None,
    ) -> List[Tuple[str, float]]:
        """Returns list of (note_id, similarity_score) sorted by similarity desc."""
        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, self._collection.count() or 1),
            "include": ["distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)
        ids = results["ids"][0]
        distances = results["distances"][0]
        # ChromaDB cosine distance: 0 = identical, 2 = opposite
        # Convert to similarity: 1 - (distance / 2)
        return [(nid, 1.0 - d / 2.0) for nid, d in zip(ids, distances)]

    def delete_by_document(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        return self._collection.count()
