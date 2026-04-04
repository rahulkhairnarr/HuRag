"""Baseline RAG retriever — vanilla vector search on raw source text.

This is the strawman against which HuRag is compared.  Key differences
vs HuRag Full:

    Baseline RAG              HuRag Vector              HuRag Full
    ─────────────────────     ─────────────────────     ─────────────────────
    Embeds raw source text    Embeds enriched notes     Embeds enriched notes
    No graph expansion        No graph expansion        BFS graph expansion
    ChromaDB cosine sim       ChromaDB cosine sim       Vector + graph merge

All three share the same embedder so embedding quality is held constant.
The only variables are (a) what text is embedded and (b) whether graph
traversal is used — isolating those two contributions.
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings


# ---------------------------------------------------------------------------
# In-process ChromaDB collection for raw chunk embeddings
# ---------------------------------------------------------------------------

class BaselineVectorStore:
    """A separate ChromaDB collection holding raw-text embeddings.

    Uses a different collection name ("baseline_raw_chunks") from HuRag's
    "notes" collection so the two stores never interfere.
    """

    COLLECTION_NAME = "baseline_raw_chunks"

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
        chunk_ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[dict],
    ) -> None:
        self._collection.upsert(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def query(
        self,
        query_embedding: List[float],
        n_results: int = 10,
    ) -> List[Tuple[str, float]]:
        """Return [(chunk_id, similarity_score)] sorted by similarity desc."""
        count = self._collection.count()
        if count == 0:
            return []
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, count),
            "include": ["distances"],
        }
        results = self._collection.query(**kwargs)
        ids = results["ids"][0]
        distances = results["distances"][0]
        # ChromaDB cosine distance → similarity: 1 - d/2
        return [(cid, 1.0 - d / 2.0) for cid, d in zip(ids, distances)]

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        """Delete all items (useful between benchmark runs)."""
        if self._client and self._collection:
            try:
                self._client.delete_collection(self.COLLECTION_NAME)
            except Exception:
                pass
            self._collection = self._client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )


# ---------------------------------------------------------------------------
# Retrieval result dataclass (mirrors HuRag's RetrievalResult)
# ---------------------------------------------------------------------------

@dataclass
class BaselineRetrievalResult:
    query: str
    chunk_ids: List[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)        # chunk_id -> score
    texts: List[str] = field(default_factory=list)   # raw source texts
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Baseline retriever
# ---------------------------------------------------------------------------

class BaselineRetriever:
    """Pure vector-search retriever using raw source-text embeddings.

    Ingestion:
        index_passages(passages, embedder) — embeds source text, stores in
        BaselineVectorStore.

    Query:
        retrieve(query, embedder, top_k) → BaselineRetrievalResult
    """

    def __init__(self, vector_store: BaselineVectorStore):
        self._vs = vector_store
        # chunk_id -> raw text (in-memory cache to build context strings)
        self._text_cache: dict = {}

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def index_passages(
        self,
        passages: List[Any],  # CorpusPassage list
        embedder: Any,
    ) -> None:
        """Embed each passage's raw text and store in the vector store.

        Args:
            passages: List of CorpusPassage objects from benchmarks.dataset.
            embedder: Object with .embed(texts) -> List[List[float]] and
                      .embed_one(text) -> List[float].
        """
        texts = [p.text for p in passages]
        embeddings = embedder.embed(texts)
        self._vs.upsert(
            chunk_ids=[p.id for p in passages],
            embeddings=embeddings,
            documents=texts,
            metadatas=[{"title": p.title, "passage_id": p.id} for p in passages],
        )
        for p in passages:
            self._text_cache[p.id] = p.text

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        embedder: Any,
        top_k: int = 10,
    ) -> BaselineRetrievalResult:
        """Retrieve top-K passages by cosine similarity to the query.

        Args:
            query:    Natural language query string.
            embedder: Same embedder used during indexing.
            top_k:    Number of results to return.

        Returns:
            BaselineRetrievalResult with chunk_ids ordered by score desc.
        """
        t0 = time.perf_counter()

        query_embedding = embedder.embed_one(query)
        hits = self._vs.query(query_embedding, n_results=top_k)

        chunk_ids = [cid for cid, _ in hits]
        scores = {cid: score for cid, score in hits}
        texts = [self._text_cache.get(cid, "") for cid in chunk_ids]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return BaselineRetrievalResult(
            query=query,
            chunk_ids=chunk_ids,
            scores=scores,
            texts=texts,
            latency_ms=latency_ms,
        )


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def make_baseline_retriever(persist_dir: Optional[str] = None) -> Tuple[BaselineRetriever, BaselineVectorStore]:
    """Create a ready-to-use BaselineRetriever with its own ChromaDB store.

    Args:
        persist_dir: Directory for ChromaDB persistence.  If None a temporary
                     directory is used (ephemeral — suitable for tests).

    Returns:
        (retriever, vector_store) tuple.
    """
    if persist_dir is None:
        persist_dir = tempfile.mkdtemp(prefix="hurag_baseline_")
    store = BaselineVectorStore(persist_dir=persist_dir)
    store.init()
    return BaselineRetriever(vector_store=store), store
