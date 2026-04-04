"""Benchmark runner — compares Baseline RAG, HuRag Vector, HuRag Full, and PageIndex.

The runner sets up an in-process environment (no server required):
  - KeywordEmbedder    : deterministic embedder (no ML model needed)
  - BaselineRetriever  : raw-text vector search
  - HybridRetriever    : enriched-note vector search ± graph BFS
  - PageIndexRetriever : hierarchical tree-index, vectorless navigation

Systems compared:
    Baseline RAG  — embeds raw source text, cosine similarity retrieval
    HuRag Vector  — embeds enriched notes, cosine similarity retrieval
    HuRag Full    — enriched notes + BFS graph expansion
    PageIndex     — builds a topic-hierarchy tree; navigates by title/concept
                    scoring (no vector store at query time)

Usage:
    python -m benchmarks.runner

Or from Python:
    from benchmarks.runner import BenchmarkRunner, build_environment
    env = await build_environment()
    runner = BenchmarkRunner(**env)
    report = await runner.run()
    runner.print_report(report)
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from benchmarks.baseline_rag import BaselineRetriever, make_baseline_retriever
from benchmarks.dataset import (
    ALL_BENCHMARK_QUESTIONS,
    ALL_CORPUS_PASSAGES,
    BenchmarkQuestion,
    CorpusPassage,
)
from benchmarks.embedder import KeywordEmbedder
from benchmarks.metrics import aggregate_results, compute_retrieval_metrics
from benchmarks.page_index import PageIndexRetriever, make_page_index_retriever


# ---------------------------------------------------------------------------
# Per-system, per-query result
# ---------------------------------------------------------------------------

@dataclass
class QueryResult:
    question_id: str
    system_name: str
    retrieved_ids: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    requires_graph: bool = False


@dataclass
class BenchmarkReport:
    """Full benchmark report: per-query results + aggregate stats per system."""

    systems: List[str]
    per_query: List[QueryResult] = field(default_factory=list)
    # system_name -> aggregate metric dict
    aggregate: Dict[str, Dict[str, float]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Environment builder — wires up all components with temp storage
# ---------------------------------------------------------------------------

async def build_environment(
    data_dir: Optional[str] = None,
    passages: Optional[List[CorpusPassage]] = None,
) -> dict:
    """Create and populate all in-process components for benchmarking.

    Returns a dict suitable for **-expanding into BenchmarkRunner.__init__.

    Steps:
        1. Create temp directories for each store
        2. Populate BaselineVectorStore with raw-text embeddings
        3. Populate HuRag VectorStore with enriched-note embeddings
        4. Build HuRag knowledge graph from passage concepts/relationships
        5. Persist notes in SQLite for HybridRetriever to load
        6. Build PageIndex hierarchical tree from passages

    All LLM calls are bypassed — notes are pre-built from dataset metadata.
    """
    import uuid

    from hurag.db.graph_store import GraphStore
    from hurag.db.sqlite import SQLiteDB
    from hurag.db.vector_store import VectorStore
    from hurag.graph.builder import GraphBuilder
    from hurag.models.document import Chunk, SourceDocument
    from hurag.models.note import Relationship, RetrievalNote
    from hurag.retrieval.retriever import HybridRetriever

    if data_dir is None:
        data_dir = tempfile.mkdtemp(prefix="hurag_bench_")

    if passages is None:
        passages = ALL_CORPUS_PASSAGES

    embedder = KeywordEmbedder()

    # ── 1. Baseline retriever ─────────────────────────────────────────────────
    baseline_retriever, _ = make_baseline_retriever(
        persist_dir=os.path.join(data_dir, "baseline_chroma")
    )
    baseline_retriever.index_passages(passages, embedder)

    # ── 2. HuRag components ───────────────────────────────────────────────────
    db = SQLiteDB(db_path=os.path.join(data_dir, "hurag.db"))
    await db.init()

    vs = VectorStore(persist_dir=os.path.join(data_dir, "hurag_chroma"))
    vs.init()

    gs = GraphStore(graph_path=os.path.join(data_dir, "graph", "graph.graphml"))
    gs.load()

    graph_builder = GraphBuilder(gs)

    # ── 3. Build documents, chunks, enriched notes ───────────────────────────
    note_ids_by_passage: Dict[str, str] = {}
    all_notes: List[RetrievalNote] = []

    for passage in passages:
        doc_id = str(uuid.uuid4())
        chunk_id = str(uuid.uuid4())

        # Minimal SourceDocument
        doc = SourceDocument(
            id=doc_id,
            title=passage.title,
            source_type="text",
            source_path=f"benchmark://{passage.id}",
            content_hash=passage.id,  # use passage id as stable hash
            total_chunks=1,
            status="done",
        )
        await db.upsert_document(doc)

        # Minimal Chunk (Chunk model uses field name `index`, not `chunk_index`)
        chunk = Chunk(
            id=chunk_id,
            document_id=doc_id,
            index=0,
            text=passage.text,
        )
        await db.insert_chunks([chunk])

        # Pre-built RetrievalNote (bypasses LLM note generation)
        relationships = [
            Relationship(subject=s, predicate=p, obj=o, confidence=c)
            for s, p, o, c in passage.relationships
        ]
        note = RetrievalNote(
            id=passage.id,           # use passage id as note id for easy lookup
            document_id=doc_id,
            chunk_id=chunk_id,
            chunk_index=0,
            source_text=passage.text,
            title=passage.title,
            summary=passage.text[:200],
            key_facts=[f"Key concept: {c}" for c in passage.concepts[:4]],
            concepts=passage.concepts,
            relationships=relationships,
            importance_score=passage.importance_score,
        )
        note.embedding_text = note.build_embedding_text()
        all_notes.append(note)
        note_ids_by_passage[passage.id] = note.id

    # ── 4. Embed enriched notes and store in HuRag vector store ──────────────
    embedding_texts = [n.embedding_text for n in all_notes]
    embeddings = embedder.embed(embedding_texts)

    vs.upsert(
        note_ids=[n.id for n in all_notes],
        embeddings=embeddings,
        documents=embedding_texts,
        metadatas=[{
            "document_id": n.document_id,
            "chunk_index": n.chunk_index,
            "importance_score": n.importance_score,
            "source_type": "text",
        } for n in all_notes],
    )

    # ── 5. Build knowledge graph and persist notes ────────────────────────────
    for note in all_notes:
        node_ids = graph_builder.integrate_note(note)
        note.graph_node_ids = node_ids
        await db.upsert_note(note)
        await db.update_note_graph_nodes(note.id, node_ids)

    gs.save()

    # ── 6. Build HybridRetriever (no LLM needed for retrieval-only benchmark) ─
    hybrid_retriever = HybridRetriever(
        db=db,
        vector_store=vs,
        graph_store=gs,
        embedder=embedder,
        llm_provider=None,   # not used for retrieve()-only calls
        top_k=10,
        graph_hops=2,
    )

    # ── 7. Build PageIndex tree (vectorless, no LLM needed) ──────────────────
    page_index_retriever = make_page_index_retriever(passages)

    return {
        "baseline_retriever": baseline_retriever,
        "hybrid_retriever": hybrid_retriever,
        "page_index_retriever": page_index_retriever,
        "embedder": embedder,
    }


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

class BenchmarkRunner:
    """Runs the benchmark comparing Baseline RAG, HuRag Vector, HuRag Full, and PageIndex."""

    SYSTEMS = ["Baseline RAG", "HuRag Vector", "HuRag Full", "PageIndex"]

    def __init__(
        self,
        baseline_retriever: BaselineRetriever,
        hybrid_retriever: Any,  # HybridRetriever
        page_index_retriever: PageIndexRetriever,
        embedder: KeywordEmbedder,
        questions: Optional[List[BenchmarkQuestion]] = None,
        top_k: int = 5,
    ):
        self._baseline = baseline_retriever
        self._hurag = hybrid_retriever
        self._page_index = page_index_retriever
        self._embedder = embedder
        self._questions = questions or ALL_BENCHMARK_QUESTIONS
        self._top_k = top_k

    async def run(self) -> BenchmarkReport:
        """Run all questions against all systems and return a BenchmarkReport."""
        report = BenchmarkReport(systems=self.SYSTEMS)

        for question in self._questions:
            results = await self._run_question(question)
            report.per_query.extend(results)

        # Aggregate per system
        for system in self.SYSTEMS:
            sys_results = [r for r in report.per_query if r.system_name == system]
            if sys_results:
                report.aggregate[system] = aggregate_results(
                    [r.metrics for r in sys_results]
                )

        return report

    async def _run_question(self, question: BenchmarkQuestion) -> List[QueryResult]:
        results = []

        # ── Baseline RAG ──────────────────────────────────────────────────────
        t0 = time.perf_counter()
        baseline_result = self._baseline.retrieve(
            question.query, self._embedder, top_k=self._top_k
        )
        baseline_latency = (time.perf_counter() - t0) * 1000.0

        results.append(QueryResult(
            question_id=question.id,
            system_name="Baseline RAG",
            retrieved_ids=baseline_result.chunk_ids,
            metrics=compute_retrieval_metrics(
                baseline_result.chunk_ids, question.relevant_ids
            ),
            latency_ms=baseline_latency,
            requires_graph=question.requires_graph,
        ))

        # ── HuRag Vector (no graph) ───────────────────────────────────────────
        t0 = time.perf_counter()
        vector_result = await self._hurag.retrieve(
            question.query, top_k=self._top_k, use_graph=False
        )
        vector_latency = (time.perf_counter() - t0) * 1000.0

        retrieved_vector = [n.id for n in vector_result.notes]
        results.append(QueryResult(
            question_id=question.id,
            system_name="HuRag Vector",
            retrieved_ids=retrieved_vector,
            metrics=compute_retrieval_metrics(retrieved_vector, question.relevant_ids),
            latency_ms=vector_latency,
            requires_graph=question.requires_graph,
        ))

        # ── HuRag Full (vector + graph) ───────────────────────────────────────
        t0 = time.perf_counter()
        full_result = await self._hurag.retrieve(
            question.query, top_k=self._top_k, use_graph=True
        )
        full_latency = (time.perf_counter() - t0) * 1000.0

        retrieved_full = [n.id for n in full_result.notes]
        results.append(QueryResult(
            question_id=question.id,
            system_name="HuRag Full",
            retrieved_ids=retrieved_full,
            metrics=compute_retrieval_metrics(retrieved_full, question.relevant_ids),
            latency_ms=full_latency,
            requires_graph=question.requires_graph,
        ))

        # ── PageIndex (hierarchical tree navigation, no vectors) ─────────────
        t0 = time.perf_counter()
        pi_result = self._page_index.retrieve(question.query, top_k=self._top_k)
        pi_latency = (time.perf_counter() - t0) * 1000.0

        results.append(QueryResult(
            question_id=question.id,
            system_name="PageIndex",
            retrieved_ids=pi_result.retrieved_ids,
            metrics=compute_retrieval_metrics(pi_result.retrieved_ids, question.relevant_ids),
            latency_ms=pi_latency,
            requires_graph=question.requires_graph,
        ))

        return results

    # ── Reporting ─────────────────────────────────────────────────────────────

    def print_report(self, report: BenchmarkReport) -> None:
        """Print a formatted comparison table to stdout."""
        K_VALUES = [1, 3, 5]
        W = 80
        print("\n" + "=" * W)
        print("  HuRag Benchmark Results  (Baseline | HuRag Vector | HuRag Full | PageIndex)")
        print("=" * W)

        # Per-question breakdown
        print("\n── Per-question detail (Recall@5 / Precision@5 / MRR) ──────────────────────")
        header = f"{'Question':<26} {'System':<18} {'R@5':>6} {'P@5':>6} {'MRR':>6} {'ms':>7}"
        print(header)
        print("-" * W)
        prev_q = ""
        for r in report.per_query:
            q_label = r.question_id if r.question_id != prev_q else ""
            graph_flag = (
                " *" if r.requires_graph and r.system_name in ("HuRag Full", "PageIndex")
                else "  "
            )
            print(
                f"{q_label:<26} {r.system_name:<18}"
                f" {r.metrics.get('recall@5', 0):.3f}"
                f" {r.metrics.get('precision@5', 0):.3f}"
                f" {r.metrics.get('mrr', 0):.3f}"
                f" {r.latency_ms:>7.1f}"
                f"{graph_flag}"
            )
            prev_q = r.question_id

        # Overall aggregate table
        print("\n── Aggregate — all questions ────────────────────────────────────────────────")
        self._print_aggregate_table(report, report.per_query, K_VALUES, W)

        # PageIndex-specific section: hierarchical questions
        hier_qids = {
            "q_cnn_architecture", "q_rnn_sequential", "q_evaluation_metrics",
            "q_crossval_limited_data", "q_dl_training_complete", "q_regularization_techniques",
        }
        hier_results = [r for r in report.per_query if r.question_id in hier_qids]
        if hier_results:
            print("\n── Hierarchical questions (PageIndex advantage domain) ───────────────────────")
            self._print_aggregate_table(report, hier_results, K_VALUES, W)

        # Original questions only
        orig_results = [r for r in report.per_query if r.question_id not in hier_qids]
        if orig_results:
            print("\n── Original questions only ──────────────────────────────────────────────────")
            self._print_aggregate_table(report, orig_results, K_VALUES, W)

        print("\n  * = question benefits from structural / graph traversal")
        print("=" * W + "\n")

    def _print_aggregate_table(
        self,
        report: BenchmarkReport,
        subset: list,
        k_values: list,
        width: int,
    ) -> None:
        """Print an aggregate metrics table for a subset of per_query results."""
        col_w = 10
        header = f"{'System':<18}" + "".join(
            f"{'P@'+str(k):>{col_w}}" for k in k_values
        ) + "".join(
            f"{'R@'+str(k):>{col_w}}" for k in k_values
        ) + f"{'NDCG@5':>{col_w}}{'MRR':>{col_w}}{'ms':>{col_w}}"
        print(header)
        print("-" * width)

        for system in self.SYSTEMS:
            sys_rows = [r for r in subset if r.system_name == system]
            if not sys_rows:
                continue
            agg = aggregate_results([r.metrics for r in sys_rows])
            row = f"{system:<18}"
            for k in k_values:
                row += f"{agg.get(f'precision@{k}', 0):>{col_w}.3f}"
            for k in k_values:
                row += f"{agg.get(f'recall@{k}', 0):>{col_w}.3f}"
            row += f"{agg.get('ndcg@5', 0):>{col_w}.3f}"
            row += f"{agg.get('mrr', 0):>{col_w}.3f}"
            avg_ms = sum(r.latency_ms for r in sys_rows) / len(sys_rows)
            row += f"{avg_ms:>{col_w}.1f}"
            print(row)


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

async def _main() -> None:
    print("Building benchmark environment...")
    env = await build_environment()
    runner = BenchmarkRunner(**env)
    print("Running benchmark...")
    report = await runner.run()
    runner.print_report(report)
    # Cleanly close the SQLiteDB connection to avoid event-loop teardown warnings.
    db = env["hybrid_retriever"]._db
    await db.close()


if __name__ == "__main__":
    asyncio.run(_main())
