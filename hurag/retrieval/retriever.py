"""Hybrid retriever — vector search + graph traversal.

This is where the HuRag innovation materialises at query time:

1. Embed query with the same model used at ingestion
2. Vector search: ChromaDB returns top-K*2 semantically similar notes
3. Graph expansion: BFS from those notes' graph nodes finds related notes
4. Merge scores: overlap bonus for notes found by both paths
5. Importance weighting: multiply by note.importance_score
6. Optional cross-encoder reranking
7. Assemble structured context for LLM answer generation
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from hurag.db.graph_store import GraphStore
from hurag.db.sqlite import SQLiteDB
from hurag.db.vector_store import VectorStore
from hurag.graph.traversal import GraphTraversal
from hurag.models.note import RetrievalNote
from hurag.noter.prompts import ANSWER_GENERATION_SYSTEM, ANSWER_GENERATION_USER
from hurag.providers.base import LLMMessage, LLMProvider

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    query: str
    notes: List[RetrievalNote] = field(default_factory=list)
    scores: Dict[str, float] = field(default_factory=dict)  # note_id -> score
    graph_node_ids_used: List[str] = field(default_factory=list)
    context_string: str = ""


def _build_context(notes: List[RetrievalNote], scores: Dict[str, float]) -> str:
    parts = []
    for note in notes:
        score = scores.get(note.id, 0.0)
        parts.append(
            f"[{note.title}] (relevance: {score:.2f})\n"
            f"Summary: {note.summary}\n"
            f"Key facts: {'; '.join(note.key_facts[:5])}\n"
            f"Source text:\n{note.source_text[:600]}"
        )
    return "\n\n===\n\n".join(parts)


class HybridRetriever:
    """Retrieves relevant notes using vector + graph search, then generates an answer."""

    def __init__(
        self,
        db: SQLiteDB,
        vector_store: VectorStore,
        graph_store: GraphStore,
        embedder: Any,
        llm_provider: LLMProvider,
        top_k: int = 10,
        graph_hops: int = 2,
        use_reranker: bool = False,
    ):
        self._db = db
        self._vs = vector_store
        self._gs = graph_store
        self._embedder = embedder
        self._llm = llm_provider
        self._top_k = top_k
        self._traversal = GraphTraversal(graph_store)
        self._graph_hops = graph_hops
        self._use_reranker = use_reranker
        self._reranker = None

    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        use_graph: bool = True,
        document_id: Optional[str] = None,
    ) -> RetrievalResult:
        """Find the most relevant notes for a query."""
        k = top_k or self._top_k

        # ── Step 1: Embed query ───────────────────────────────────────────────
        query_embedding = self._embedder.embed_one(query)

        # ── Step 2: Vector search (over-fetch) ────────────────────────────────
        where = {"document_id": document_id} if document_id else None
        vector_hits = self._vs.query(query_embedding, n_results=k * 2, where=where)
        # vector_hits: [(note_id, similarity_score), ...]
        scores: Dict[str, float] = {nid: score for nid, score in vector_hits}
        seed_note_ids = [nid for nid, _ in vector_hits]

        graph_nodes_used: List[str] = []

        if use_graph and seed_note_ids:
            # ── Step 3: Graph context expansion ──────────────────────────────
            # Build note_id -> graph_node_ids mapping from DB
            seed_notes = await self._db.get_notes_by_ids(seed_note_ids)
            note_to_nodes = {n.id: n.graph_node_ids for n in seed_notes}

            graph_expanded = self._traversal.expand_context(
                seed_note_ids=seed_note_ids,
                note_to_nodes=note_to_nodes,
                hops=self._graph_hops,
            )

            # Track which graph nodes contributed
            for note in seed_notes:
                graph_nodes_used.extend(note.graph_node_ids)

            # ── Step 4: Merge scores ──────────────────────────────────────────
            for note_id, graph_score in graph_expanded.items():
                if note_id in scores:
                    # Found by both: overlap bonus
                    scores[note_id] = max(scores[note_id], graph_score) * 1.1
                else:
                    scores[note_id] = graph_score

        # ── Step 5: Importance weighting ─────────────────────────────────────
        all_note_ids = list(scores.keys())
        all_notes = await self._db.get_notes_by_ids(all_note_ids)
        note_map = {n.id: n for n in all_notes}

        for note_id, score in list(scores.items()):
            if note_id in note_map:
                scores[note_id] = score * note_map[note_id].importance_score

        # ── Step 6: Optional reranking ────────────────────────────────────────
        if self._use_reranker and all_notes:
            scores = self._rerank(query, all_notes, scores)

        # ── Step 7: Select top-K and return ──────────────────────────────────
        sorted_ids = sorted(scores, key=lambda x: -scores[x])[:k]
        top_notes = [note_map[nid] for nid in sorted_ids if nid in note_map]
        top_scores = {nid: scores[nid] for nid in sorted_ids if nid in note_map}

        context = _build_context(top_notes, top_scores)

        return RetrievalResult(
            query=query,
            notes=top_notes,
            scores=top_scores,
            graph_node_ids_used=list(set(graph_nodes_used)),
            context_string=context,
        )

    async def answer(self, query: str, result: RetrievalResult):
        """Stream LLM answer tokens given a RetrievalResult."""
        if not result.notes:
            yield "I couldn't find relevant information in the knowledge base for that query."
            return

        prompt = ANSWER_GENERATION_USER.format(
            query=query,
            context=result.context_string,
        )
        async for token in self._llm.stream(
            messages=[
                LLMMessage(role="system", content=ANSWER_GENERATION_SYSTEM),
                LLMMessage(role="user", content=prompt),
            ],
            temperature=0.3,
            max_tokens=2048,
        ):
            yield token

    def _rerank(
        self,
        query: str,
        notes: List[RetrievalNote],
        scores: Dict[str, float],
    ) -> Dict[str, float]:
        """Cross-encoder reranking (runs only when use_reranker=True)."""
        try:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

            pairs = [(query, note.summary) for note in notes]
            ce_scores = self._reranker.predict(pairs)
            return {note.id: float(ce_scores[i]) for i, note in enumerate(notes)}
        except Exception as e:
            logger.warning("Reranker failed (%s), using original scores", e)
            return scores
