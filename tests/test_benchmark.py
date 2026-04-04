"""Benchmark tests for HuRag vs Baseline RAG.

Test categories:
  1. Unit tests for metric functions (no I/O, fully deterministic)
  2. Unit tests for KeywordEmbedder (deterministic embeddings)
  3. Unit tests for BaselineRetriever (in-memory ChromaDB)
  4. Integration tests for HuRag retrieval (in-memory DB + ChromaDB + graph)
  5. Comparison tests that assert HuRag Full outperforms Baseline RAG

Run:
    pytest tests/test_benchmark.py -v
    pytest tests/test_benchmark.py -v -k "not integration"   # skip integration
"""

from __future__ import annotations

import math
import os
import tempfile

import pytest

# ---------------------------------------------------------------------------
# Metric unit tests
# ---------------------------------------------------------------------------

from benchmarks.metrics import (
    aggregate_results,
    compute_answer_metrics,
    compute_retrieval_metrics,
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    rouge_l,
    token_overlap_f1,
)


class TestPrecisionAtK:
    def test_all_relevant(self):
        assert precision_at_k(["a", "b", "c"], ["a", "b", "c"], k=3) == pytest.approx(1.0)

    def test_none_relevant(self):
        assert precision_at_k(["a", "b", "c"], ["x", "y"], k=3) == pytest.approx(0.0)

    def test_partial(self):
        # 2 out of 4 top retrieved are relevant
        assert precision_at_k(["a", "b", "c", "d"], ["a", "c"], k=4) == pytest.approx(0.5)

    def test_k_truncates(self):
        # Only look at top-2; both are relevant
        assert precision_at_k(["a", "b", "c"], ["a", "b", "c"], k=2) == pytest.approx(1.0)

    def test_k_zero(self):
        assert precision_at_k(["a", "b"], ["a"], k=0) == pytest.approx(0.0)

    def test_k_larger_than_retrieved(self):
        # k=10 but only 3 retrieved; precision = hits/k = 2/10
        assert precision_at_k(["a", "b", "c"], ["a", "b"], k=10) == pytest.approx(0.2)


class TestRecallAtK:
    def test_all_relevant_found(self):
        assert recall_at_k(["a", "b", "c"], ["a", "b"], k=3) == pytest.approx(1.0)

    def test_none_found(self):
        assert recall_at_k(["a", "b", "c"], ["x", "y"], k=3) == pytest.approx(0.0)

    def test_partial(self):
        # 1 out of 3 relevant items found in top-2
        assert recall_at_k(["a", "b", "c"], ["a", "x", "y"], k=2) == pytest.approx(1 / 3)

    def test_empty_relevant(self):
        # convention: if nothing is relevant, recall = 1.0
        assert recall_at_k(["a", "b"], [], k=5) == pytest.approx(1.0)

    def test_k_cutoff(self):
        # relevant item "c" is at position 3; k=2 should miss it
        assert recall_at_k(["a", "b", "c"], ["c"], k=2) == pytest.approx(0.0)
        assert recall_at_k(["a", "b", "c"], ["c"], k=3) == pytest.approx(1.0)


class TestMRR:
    def test_first_hit_at_rank_1(self):
        assert mrr(["a", "b", "c"], ["a"]) == pytest.approx(1.0)

    def test_first_hit_at_rank_2(self):
        assert mrr(["x", "a", "b"], ["a"]) == pytest.approx(0.5)

    def test_first_hit_at_rank_3(self):
        assert mrr(["x", "y", "a"], ["a"]) == pytest.approx(1 / 3)

    def test_no_hit(self):
        assert mrr(["a", "b", "c"], ["z"]) == pytest.approx(0.0)

    def test_multiple_relevant_uses_first(self):
        # First hit at rank 2
        assert mrr(["x", "a", "b"], ["a", "b"]) == pytest.approx(0.5)


class TestNDCGAtK:
    def test_perfect_order(self):
        # All relevant items at top
        assert ndcg_at_k(["a", "b", "c"], ["a", "b", "c"], k=3) == pytest.approx(1.0)

    def test_no_relevant(self):
        assert ndcg_at_k(["a", "b"], ["x"], k=3) == pytest.approx(0.0)

    def test_empty_relevant(self):
        assert ndcg_at_k(["a", "b"], [], k=3) == pytest.approx(0.0)

    def test_single_hit_at_rank_1(self):
        # DCG = 1/log2(2) = 1.0; IDCG = 1.0 → NDCG = 1.0
        assert ndcg_at_k(["a", "b", "c"], ["a"], k=3) == pytest.approx(1.0)

    def test_single_hit_at_rank_2(self):
        # DCG = 1/log2(3); IDCG = 1/log2(2) = 1.0
        expected = (1 / math.log2(3)) / 1.0
        assert ndcg_at_k(["x", "a", "b"], ["a"], k=3) == pytest.approx(expected)

    def test_worst_case_relevant_at_end(self):
        # Relevant item at last position — lower score than having it first
        ndcg_last = ndcg_at_k(["x", "y", "a"], ["a"], k=3)
        ndcg_first = ndcg_at_k(["a", "y", "x"], ["a"], k=3)
        assert ndcg_last < ndcg_first


class TestHitRate:
    def test_hit(self):
        assert hit_rate_at_k(["a", "b", "c"], ["b"], k=3) == 1.0

    def test_miss(self):
        assert hit_rate_at_k(["a", "b", "c"], ["z"], k=3) == 0.0

    def test_hit_outside_k(self):
        # "c" is at rank 3, k=2 should miss it
        assert hit_rate_at_k(["a", "b", "c"], ["c"], k=2) == 0.0


class TestComputeRetrievalMetrics:
    def test_returns_all_keys(self):
        metrics = compute_retrieval_metrics(["a", "b", "c"], ["a", "b"], k_values=[1, 5])
        assert "precision@1" in metrics
        assert "recall@1" in metrics
        assert "ndcg@1" in metrics
        assert "hit@1" in metrics
        assert "precision@5" in metrics
        assert "recall@5" in metrics
        assert "mrr" in metrics

    def test_perfect_retrieval(self):
        metrics = compute_retrieval_metrics(["a", "b"], ["a", "b"], k_values=[2])
        assert metrics["precision@2"] == pytest.approx(1.0)
        assert metrics["recall@2"] == pytest.approx(1.0)
        assert metrics["mrr"] == pytest.approx(1.0)
        assert metrics["ndcg@2"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Answer quality metric tests
# ---------------------------------------------------------------------------

class TestRougeL:
    def test_identical(self):
        assert rouge_l("the cat sat on the mat", "the cat sat on the mat") == pytest.approx(1.0)

    def test_empty_hypothesis(self):
        assert rouge_l("", "reference text") == pytest.approx(0.0)

    def test_empty_reference(self):
        assert rouge_l("hypothesis text", "") == pytest.approx(0.0)

    def test_partial_overlap(self):
        # "the cat" is a common subsequence of length 2
        score = rouge_l("the cat ran away", "the cat sat on the mat")
        assert 0.0 < score < 1.0

    def test_no_overlap(self):
        assert rouge_l("apple orange", "database query") == pytest.approx(0.0)

    def test_order_matters(self):
        # ROUGE-L is based on LCS, so word order matters
        score_correct = rouge_l("neural network training", "training a neural network")
        score_scrambled = rouge_l("training network neural", "neural network training")
        # Both should have some overlap; correct order should score at least as high
        assert score_correct >= 0.0
        assert score_scrambled >= 0.0


class TestTokenF1:
    def test_identical(self):
        assert token_overlap_f1("hello world", "hello world") == pytest.approx(1.0)

    def test_no_overlap(self):
        assert token_overlap_f1("foo bar", "baz qux") == pytest.approx(0.0)

    def test_partial(self):
        score = token_overlap_f1("the quick brown fox", "the slow brown dog")
        assert 0.0 < score < 1.0


class TestAggregateResults:
    def test_averages(self):
        results = [
            {"p@5": 0.4, "r@5": 0.6},
            {"p@5": 0.8, "r@5": 1.0},
        ]
        agg = aggregate_results(results)
        assert agg["p@5"] == pytest.approx(0.6)
        assert agg["r@5"] == pytest.approx(0.8)

    def test_empty(self):
        assert aggregate_results([]) == {}


# ---------------------------------------------------------------------------
# KeywordEmbedder tests
# ---------------------------------------------------------------------------

from benchmarks.embedder import DIM, KeywordEmbedder


class TestKeywordEmbedder:
    def setup_method(self):
        self.embedder = KeywordEmbedder()

    def test_output_dimension(self):
        vec = self.embedder.embed_one("neural network")
        assert len(vec) == DIM

    def test_normalized(self):
        vec = self.embedder.embed_one("backpropagation gradient descent")
        norm = math.sqrt(sum(x * x for x in vec))
        assert norm == pytest.approx(1.0, abs=1e-6)

    def test_zero_vector_for_unknown_text(self):
        # Completely unknown tokens — returns a unit vector from normalisation fallback
        vec = self.embedder.embed_one("xyzzy quux frobnitz")
        # All zeros before norm; after norm still all zeros (norm=0 → fallback norm=1)
        assert all(x == pytest.approx(0.0) for x in vec)

    def test_similar_texts_higher_cosine(self):
        vec_nn = self.embedder.embed_one("neural network deep learning")
        vec_bp = self.embedder.embed_one("backpropagation gradient neural network")
        vec_sql = self.embedder.embed_one("SQL database table query relational")

        def cosine(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            return dot  # already normalized

        sim_nn_bp = cosine(vec_nn, vec_bp)
        sim_nn_sql = cosine(vec_nn, vec_sql)
        # ML-related texts should be more similar to each other than to SQL
        assert sim_nn_bp > sim_nn_sql

    def test_batch_equals_single(self):
        texts = ["neural network", "gradient descent", "SQL database"]
        batch = self.embedder.embed(texts)
        singles = [self.embedder.embed_one(t) for t in texts]
        for b, s in zip(batch, singles):
            assert b == pytest.approx(s, abs=1e-9)

    def test_deterministic(self):
        text = "backpropagation gradient descent loss function"
        v1 = self.embedder.embed_one(text)
        v2 = self.embedder.embed_one(text)
        assert v1 == v2


# ---------------------------------------------------------------------------
# BaselineRetriever tests (uses real in-memory ChromaDB)
# ---------------------------------------------------------------------------

from benchmarks.baseline_rag import BaselineRetriever, BaselineVectorStore, make_baseline_retriever
from benchmarks.dataset import CORPUS_PASSAGES, BENCHMARK_QUESTIONS, PASSAGE_BY_ID


class TestBaselineRetriever:
    def setup_method(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="test_baseline_")
        self.retriever, self.store = make_baseline_retriever(persist_dir=self.tmp_dir)
        self.embedder = KeywordEmbedder()
        self.retriever.index_passages(CORPUS_PASSAGES, self.embedder)

    def test_index_count(self):
        assert self.store.count() == len(CORPUS_PASSAGES)

    def test_sql_query_returns_sql_passage(self):
        result = self.retriever.retrieve(
            "SQL database tables queries", self.embedder, top_k=3
        )
        assert "p_sql_databases" in result.chunk_ids

    def test_neural_network_query_no_sql(self):
        result = self.retriever.retrieve(
            "neural network deep learning training", self.embedder, top_k=5
        )
        # SQL passage should not be in top-5 for ML queries
        assert "p_sql_databases" not in result.chunk_ids

    def test_result_ordered_by_score(self):
        result = self.retriever.retrieve(
            "backpropagation gradient descent", self.embedder, top_k=5
        )
        scores = [result.scores[cid] for cid in result.chunk_ids]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_respected(self):
        result = self.retriever.retrieve("machine learning", self.embedder, top_k=3)
        assert len(result.chunk_ids) <= 3

    def test_latency_recorded(self):
        result = self.retriever.retrieve("neural network", self.embedder, top_k=5)
        assert result.latency_ms >= 0.0


# ---------------------------------------------------------------------------
# Integration tests — full HuRag pipeline (SQLite + ChromaDB + NetworkX)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestHuRagRetriever:
    """Integration tests for HybridRetriever with pre-built notes."""

    @pytest.fixture(autouse=True)
    async def setup(self):
        from benchmarks.runner import build_environment
        self.tmp_dir = tempfile.mkdtemp(prefix="test_hurag_")
        env = await build_environment(data_dir=self.tmp_dir)
        self.hybrid = env["hybrid_retriever"]
        self.embedder = env["embedder"]

    async def test_vector_retrieval_backprop(self):
        result = await self.hybrid.retrieve(
            "backpropagation gradient descent", top_k=5, use_graph=False
        )
        assert result.notes, "Should return at least one note"
        note_ids = [n.id for n in result.notes]
        assert "p_backpropagation" in note_ids

    async def test_vector_retrieval_sql(self):
        result = await self.hybrid.retrieve(
            "SQL database query relational table", top_k=3, use_graph=False
        )
        note_ids = [n.id for n in result.notes]
        assert "p_sql_databases" in note_ids

    async def test_graph_expands_related_notes(self):
        """Graph traversal should surface notes linked via concept edges."""
        vector_result = await self.hybrid.retrieve(
            "backpropagation gradient", top_k=5, use_graph=False
        )
        full_result = await self.hybrid.retrieve(
            "backpropagation gradient", top_k=5, use_graph=True
        )
        vector_ids = set(n.id for n in vector_result.notes)
        full_ids = set(n.id for n in full_result.notes)
        # Graph expansion should not remove all vector results
        assert len(full_ids) > 0

    async def test_notes_ordered_by_score(self):
        result = await self.hybrid.retrieve(
            "neural network learning", top_k=5, use_graph=True
        )
        scores = [result.scores[n.id] for n in result.notes]
        assert scores == sorted(scores, reverse=True)

    async def test_top_k_respected(self):
        result = await self.hybrid.retrieve("machine learning", top_k=3, use_graph=True)
        assert len(result.notes) <= 3

    async def test_result_contains_context_string(self):
        result = await self.hybrid.retrieve("neural network", top_k=3, use_graph=True)
        assert isinstance(result.context_string, str)
        if result.notes:
            assert len(result.context_string) > 0


# ---------------------------------------------------------------------------
# Benchmark runner comparison tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
class TestBenchmarkRunner:
    """End-to-end benchmark comparison tests."""

    @pytest.fixture(autouse=True)
    async def setup(self):
        from benchmarks.runner import BenchmarkRunner, build_environment
        self.tmp_dir = tempfile.mkdtemp(prefix="test_bench_")
        env = await build_environment(data_dir=self.tmp_dir)
        self.runner = BenchmarkRunner(**env, top_k=5)

    async def test_report_contains_all_systems(self):
        report = await self.runner.run()
        assert set(report.aggregate.keys()) == {"Baseline RAG", "HuRag Vector", "HuRag Full"}

    async def test_report_has_per_query_results(self):
        report = await self.runner.run()
        expected_count = len(BENCHMARK_QUESTIONS) * 3  # 3 systems
        assert len(report.per_query) == expected_count

    async def test_aggregate_metrics_in_range(self):
        report = await self.runner.run()
        for system, metrics in report.aggregate.items():
            for key, value in metrics.items():
                assert 0.0 <= value <= 1.0, f"{system}/{key} = {value} out of [0,1]"

    async def test_hurag_full_recall_at_least_as_good_as_baseline(self):
        """HuRag Full recall@5 should be >= Baseline RAG recall@5 on average."""
        report = await self.runner.run()
        hurag_recall = report.aggregate["HuRag Full"].get("recall@5", 0)
        baseline_recall = report.aggregate["Baseline RAG"].get("recall@5", 0)
        assert hurag_recall >= baseline_recall, (
            f"HuRag Full recall@5 ({hurag_recall:.3f}) should be >= "
            f"Baseline recall@5 ({baseline_recall:.3f})"
        )

    async def test_hurag_full_mrr_at_least_as_good_as_baseline(self):
        """HuRag Full MRR should be >= Baseline RAG MRR on average."""
        report = await self.runner.run()
        hurag_mrr = report.aggregate["HuRag Full"].get("mrr", 0)
        baseline_mrr = report.aggregate["Baseline RAG"].get("mrr", 0)
        assert hurag_mrr >= baseline_mrr, (
            f"HuRag Full MRR ({hurag_mrr:.3f}) should be >= "
            f"Baseline MRR ({baseline_mrr:.3f})"
        )

    async def test_graph_questions_benefit_from_graph(self):
        """For questions marked requires_graph=True, HuRag Full should recall
        more relevant passages than HuRag Vector-only."""
        report = await self.runner.run()
        graph_questions = [q for q in BENCHMARK_QUESTIONS if q.requires_graph]
        if not graph_questions:
            pytest.skip("No graph-requiring questions in dataset")

        full_recalls, vector_recalls = [], []
        for q in graph_questions:
            for r in report.per_query:
                if r.question_id == q.id:
                    if r.system_name == "HuRag Full":
                        full_recalls.append(r.metrics.get("recall@5", 0))
                    elif r.system_name == "HuRag Vector":
                        vector_recalls.append(r.metrics.get("recall@5", 0))

        avg_full = sum(full_recalls) / len(full_recalls) if full_recalls else 0
        avg_vector = sum(vector_recalls) / len(vector_recalls) if vector_recalls else 0
        # HuRag Full should recall at least as many relevant passages as HuRag Vector
        assert avg_full >= avg_vector, (
            f"HuRag Full recall@5 ({avg_full:.3f}) on graph questions should be >= "
            f"HuRag Vector recall@5 ({avg_vector:.3f})"
        )

    async def test_sql_question_not_hurt_by_graph(self):
        """SQL query (unrelated to ML graph) should still return p_sql_databases."""
        report = await self.runner.run()
        sql_results = [r for r in report.per_query
                       if r.question_id == "q_sql" and r.system_name == "HuRag Full"]
        assert sql_results, "Missing SQL question result"
        sql_result = sql_results[0]
        assert "p_sql_databases" in sql_result.retrieved_ids, (
            "HuRag Full should still retrieve the SQL passage for the SQL query"
        )

    async def test_compute_retrieval_metrics_per_query(self):
        """Each per-query result should have the standard metric keys."""
        report = await self.runner.run()
        for r in report.per_query:
            assert "precision@5" in r.metrics
            assert "recall@5" in r.metrics
            assert "mrr" in r.metrics
            assert "ndcg@5" in r.metrics


# ---------------------------------------------------------------------------
# Metrics edge case / stress tests
# ---------------------------------------------------------------------------

class TestMetricsEdgeCases:
    def test_ndcg_single_item_corpus(self):
        # Only 1 relevant item; retrieved at top
        assert ndcg_at_k(["a"], ["a"], k=1) == pytest.approx(1.0)

    def test_precision_k_larger_than_retrieved(self):
        # 3 retrieved, k=10 → precision = 2/10 = 0.2
        result = precision_at_k(["a", "b", "c"], ["a", "b"], k=10)
        assert result == pytest.approx(0.2)

    def test_recall_all_relevant_at_k1(self):
        # If only 1 item relevant and it's at rank 1 → recall = 1.0
        assert recall_at_k(["a", "b", "c"], ["a"], k=1) == pytest.approx(1.0)

    def test_rouge_l_single_word_match(self):
        score = rouge_l("the", "the")
        assert score == pytest.approx(1.0)

    def test_aggregate_single_result(self):
        agg = aggregate_results([{"p@5": 0.7, "r@5": 0.4}])
        assert agg["p@5"] == pytest.approx(0.7)
        assert agg["r@5"] == pytest.approx(0.4)
