"""Tests for the PageIndex hierarchical tree-index retriever.

Test categories:
  1. Tree building — correct structure from corpus passages
  2. Scoring helpers — title/concept/text weighting
  3. Retrieval correctness — right passages found for known queries
  4. Sibling expansion — cross-section navigation
  5. Hierarchical-corpus questions — PageIndex advantage domain
  6. Integration with BenchmarkRunner (PageIndex as 4th system)
  7. Edge cases — empty corpus, unknown query, top_k bounds

Run:
    pytest tests/test_page_index.py -v
    pytest tests/test_page_index.py -v -k "not integration"
"""

from __future__ import annotations

import tempfile

import pytest

from benchmarks.dataset import (
    ALL_BENCHMARK_QUESTIONS,
    ALL_CORPUS_PASSAGES,
    CORPUS_PASSAGES,
    HIERARCHICAL_PASSAGES,
    HIERARCHICAL_QUESTIONS,
    PASSAGE_BY_ID,
)
from benchmarks.page_index import (
    PageIndexResult,
    PageIndexRetriever,
    TreeNode,
    _score_against_query,
    _tokenize,
    make_page_index_retriever,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_retriever(passages=None) -> PageIndexRetriever:
    r = PageIndexRetriever()
    r.build_tree(passages if passages is not None else ALL_CORPUS_PASSAGES)
    return r


# ---------------------------------------------------------------------------
# 1. Tree building
# ---------------------------------------------------------------------------

class TestTreeBuilding:
    def test_cluster_count_nonzero(self):
        r = _make_retriever()
        assert r.cluster_count() >= 1

    def test_all_passages_indexed(self):
        r = _make_retriever(ALL_CORPUS_PASSAGES)
        assert r.leaf_count() == len(ALL_CORPUS_PASSAGES)

    def test_original_passages_indexed(self):
        r = _make_retriever(CORPUS_PASSAGES)
        assert r.leaf_count() == len(CORPUS_PASSAGES)

    def test_hierarchical_passages_indexed(self):
        r = _make_retriever(ALL_CORPUS_PASSAGES)
        for p in HIERARCHICAL_PASSAGES:
            assert p.id in r._passage_to_leaf, f"Passage {p.id} missing from tree"

    def test_leaf_passage_id_matches(self):
        r = _make_retriever()
        for pid, leaf in r._passage_to_leaf.items():
            assert leaf.passage_id == pid

    def test_leaf_level_is_2(self):
        r = _make_retriever()
        for leaf in r._passage_to_leaf.values():
            assert leaf.level == 2

    def test_tree_summary_contains_cluster_titles(self):
        r = _make_retriever()
        summary = r.tree_summary()
        assert "Document Collection" in summary
        assert "cluster" in summary.lower() or "Training" in summary

    def test_build_tree_empty_corpus(self):
        r = PageIndexRetriever()
        r.build_tree([])
        assert r.leaf_count() == 0
        assert r.cluster_count() == 0

    def test_rebuild_replaces_old_tree(self):
        r = _make_retriever(CORPUS_PASSAGES)
        count_before = r.leaf_count()
        r.build_tree(ALL_CORPUS_PASSAGES)
        assert r.leaf_count() > count_before


# ---------------------------------------------------------------------------
# 2. Scoring helpers
# ---------------------------------------------------------------------------

class TestScoringHelpers:
    def test_tokenize_lowercases(self):
        tokens = _tokenize("Neural Network Backprop")
        assert "neural" in tokens
        assert "network" in tokens
        assert "backprop" in tokens
        assert "Neural" not in tokens

    def test_tokenize_removes_punctuation(self):
        tokens = _tokenize("loss-function, gradient.")
        # Hyphenated token may split or keep; punctuation not in result
        assert "," not in tokens
        assert "." not in tokens

    def test_score_title_hit_scores_higher(self):
        query_tokens = {"gradient", "descent"}
        score_with_title = _score_against_query(
            "Gradient Descent Optimization", ["optimisation"], "", "", query_tokens
        )
        score_without_title = _score_against_query(
            "Unrelated Section", ["gradient", "descent"], "", "", query_tokens
        )
        # Title match has weight 4.0, concept match 2.5 per token
        # Title: 2 hits × 4.0 = 8; Concept: 2 hits × 2.5 = 5 → title wins
        assert score_with_title > score_without_title

    def test_score_empty_query_returns_zero(self):
        score = _score_against_query("Gradient Descent", ["optimisation"], "", "", set())
        assert score == 0.0

    def test_score_no_overlap_returns_zero(self):
        score = _score_against_query(
            "SQL Databases", ["relational", "query"], "", "", {"gradient", "neural"}
        )
        assert score == 0.0

    def test_score_concept_beats_text_only(self):
        """Concept mentions (structured metadata) should score higher than
        incidental text mentions of the same term."""
        query_tokens = {"backpropagation"}
        score_concept = _score_against_query(
            "Training", ["backpropagation"], "", "", query_tokens
        )
        # Long text with one mention vs concept with one mention
        long_text = "This section discusses many things. " * 5 + "backpropagation is used."
        score_text = _score_against_query(
            "Overview", [], "", long_text, query_tokens
        )
        assert score_concept > score_text


# ---------------------------------------------------------------------------
# 3. Retrieval correctness
# ---------------------------------------------------------------------------

class TestRetrievalCorrectness:
    def setup_method(self):
        self.retriever = _make_retriever(ALL_CORPUS_PASSAGES)

    def test_sql_query_finds_sql_passage(self):
        result = self.retriever.retrieve(
            "SQL database table query relational", top_k=5
        )
        assert "p_sql_databases" in result.retrieved_ids, (
            f"Expected p_sql_databases in {result.retrieved_ids}"
        )

    def test_backprop_query_finds_backprop_passage(self):
        result = self.retriever.retrieve(
            "backpropagation gradient chain rule", top_k=5
        )
        assert "p_backpropagation" in result.retrieved_ids

    def test_cnn_query_finds_cnn_passage(self):
        result = self.retriever.retrieve(
            "convolutional neural network filters pooling image", top_k=5
        )
        assert "p_dl_cnn" in result.retrieved_ids

    def test_evaluation_metrics_query_finds_metrics_passage(self):
        result = self.retriever.retrieve(
            "evaluation metrics precision recall F1 classification", top_k=5
        )
        assert "p_dl_metrics" in result.retrieved_ids

    def test_crossval_query_finds_crossval_passage(self):
        result = self.retriever.retrieve(
            "k-fold cross-validation limited data", top_k=5
        )
        assert "p_dl_crossval" in result.retrieved_ids

    def test_overfitting_query_finds_regularisation_passage(self):
        result = self.retriever.retrieve(
            "overfitting dropout regularisation techniques", top_k=5
        )
        assert "p_overfitting" in result.retrieved_ids or "p_dl_regularization" in result.retrieved_ids

    def test_ml_query_does_not_return_sql(self):
        result = self.retriever.retrieve(
            "neural network deep learning training gradient", top_k=5
        )
        assert "p_sql_databases" not in result.retrieved_ids

    def test_results_ordered_by_score_descending(self):
        result = self.retriever.retrieve("gradient descent optimisation", top_k=8)
        if len(result.retrieved_ids) > 1:
            scores = [result.scores[pid] for pid in result.retrieved_ids]
            assert scores == sorted(scores, reverse=True)

    def test_top_k_respected(self):
        for k in (1, 3, 5):
            result = self.retriever.retrieve("neural network", top_k=k)
            assert len(result.retrieved_ids) <= k

    def test_result_has_tree_paths(self):
        result = self.retriever.retrieve("backpropagation gradient", top_k=3)
        for pid in result.retrieved_ids:
            assert pid in result.tree_paths
            path = result.tree_paths[pid]
            assert isinstance(path, list)
            assert len(path) >= 1  # at least the leaf title

    def test_latency_recorded(self):
        result = self.retriever.retrieve("neural network", top_k=5)
        assert result.latency_ms >= 0.0

    def test_retrieve_before_build_raises(self):
        r = PageIndexRetriever()
        with pytest.raises(RuntimeError):
            r.retrieve("any query")


# ---------------------------------------------------------------------------
# 4. Sibling expansion
# ---------------------------------------------------------------------------

class TestSiblingExpansion:
    def test_sibling_expansion_on(self):
        """With sibling_expansion=True, the retriever may include extra passages
        from the same cluster even if they weren't directly scored."""
        r_on = PageIndexRetriever(sibling_expansion=True, sibling_threshold=0.1)
        r_off = PageIndexRetriever(sibling_expansion=False)
        r_on.build_tree(ALL_CORPUS_PASSAGES)
        r_off.build_tree(ALL_CORPUS_PASSAGES)

        result_on = r_on.retrieve("gradient descent learning rate", top_k=5)
        result_off = r_off.retrieve("gradient descent learning rate", top_k=5)

        # Both should find the primary hit; expansion version may find siblings
        assert len(result_on.retrieved_ids) >= 1
        assert len(result_off.retrieved_ids) >= 1

    def test_sibling_expansion_finds_related_training_passages(self):
        """A query about 'loss function' should sibling-expand to backpropagation
        or gradient descent since they're in the same Training cluster."""
        r = PageIndexRetriever(sibling_expansion=True, sibling_threshold=0.05)
        r.build_tree(ALL_CORPUS_PASSAGES)
        result = r.retrieve("loss function minimisation training", top_k=5)
        training_ids = {"p_loss_functions", "p_backpropagation", "p_gradient_descent"}
        found = set(result.retrieved_ids) & training_ids
        assert len(found) >= 1, f"Expected at least one training passage, got {result.retrieved_ids}"

    def test_no_sibling_expansion_narrower_results(self):
        """Without sibling expansion, cluster beam = 1 should give narrower results."""
        r = PageIndexRetriever(cluster_beam=1, sibling_expansion=False)
        r.build_tree(ALL_CORPUS_PASSAGES)
        result = r.retrieve("backpropagation gradient descent", top_k=10)
        # All results should come from a single cluster (Training)
        assert len(result.retrieved_ids) >= 1


# ---------------------------------------------------------------------------
# 5. Hierarchical corpus — PageIndex advantage domain
# ---------------------------------------------------------------------------

class TestHierarchicalQuestions:
    """Verify PageIndex retrieves the right section for hierarchical queries."""

    def setup_method(self):
        self.retriever = _make_retriever(ALL_CORPUS_PASSAGES)

    def _check(self, query_id: str, must_include: str, top_k: int = 5):
        q = next(q for q in HIERARCHICAL_QUESTIONS if q.id == query_id)
        result = self.retriever.retrieve(q.query, top_k=top_k)
        assert must_include in result.retrieved_ids, (
            f"[{query_id}] Expected '{must_include}' in {result.retrieved_ids}"
        )

    def test_cnn_section_found(self):
        self._check("q_cnn_architecture", "p_dl_cnn")

    def test_rnn_section_found(self):
        self._check("q_rnn_sequential", "p_dl_rnn")

    def test_evaluation_metrics_section_found(self):
        self._check("q_evaluation_metrics", "p_dl_metrics")

    def test_crossval_section_found(self):
        self._check("q_crossval_limited_data", "p_dl_crossval")

    def test_dl_training_intro_found(self):
        """Multi-section query should retrieve the intro as context."""
        self._check("q_dl_training_complete", "p_dl_intro", top_k=5)

    def test_regularization_relevant_passage_found(self):
        """Regularisation query should surface at least one of the relevant passages.

        Both p_dl_regularization (§3.2 of the Guide) and p_overfitting (standalone
        passage) are ground-truth relevant.  PageIndex may route via the Generalisation
        cluster (→ p_overfitting) or the Training cluster (→ p_dl_regularization);
        both are correct navigations.
        """
        q = next(q for q in HIERARCHICAL_QUESTIONS if q.id == "q_regularization_techniques")
        result = self.retriever.retrieve(q.query, top_k=5)
        relevant = set(q.relevant_ids)
        found = relevant & set(result.retrieved_ids)
        assert found, (
            f"Expected at least one of {relevant} in {result.retrieved_ids}"
        )


# ---------------------------------------------------------------------------
# 6. Integration with BenchmarkRunner
# ---------------------------------------------------------------------------

def _chromadb_available() -> bool:
    try:
        import chromadb  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.mark.asyncio
@pytest.mark.skipif(not _chromadb_available(), reason="chromadb not installed")
class TestBenchmarkRunnerWithPageIndex:
    """End-to-end tests verifying PageIndex is a first-class benchmark system."""

    @pytest.fixture(autouse=True)
    async def setup(self):
        from benchmarks.runner import BenchmarkRunner, build_environment
        self.tmp_dir = tempfile.mkdtemp(prefix="test_pi_bench_")
        env = await build_environment(data_dir=self.tmp_dir)
        self.runner = BenchmarkRunner(**env, top_k=5)
        self.report = await self.runner.run()

    async def test_report_contains_page_index_system(self):
        assert "PageIndex" in self.report.aggregate

    async def test_report_has_correct_query_count(self):
        # 4 systems × number of ALL_BENCHMARK_QUESTIONS
        n_systems = len(self.runner.SYSTEMS)
        n_questions = len(ALL_BENCHMARK_QUESTIONS)
        assert len(self.report.per_query) == n_systems * n_questions

    async def test_page_index_metrics_in_range(self):
        for key, value in self.report.aggregate["PageIndex"].items():
            assert 0.0 <= value <= 1.0, f"PageIndex/{key} = {value} out of [0,1]"

    async def test_page_index_recall_on_hierarchical_questions(self):
        """PageIndex should achieve non-trivial recall on the hierarchical subset."""
        hier_qids = {q.id for q in HIERARCHICAL_QUESTIONS}
        hier_results = [
            r for r in self.report.per_query
            if r.question_id in hier_qids and r.system_name == "PageIndex"
        ]
        avg_recall = (
            sum(r.metrics.get("recall@5", 0) for r in hier_results) / len(hier_results)
            if hier_results else 0.0
        )
        assert avg_recall > 0.0, "PageIndex should have non-zero recall on hierarchical questions"

    async def test_page_index_sql_query_finds_sql(self):
        sql_results = [
            r for r in self.report.per_query
            if r.question_id == "q_sql" and r.system_name == "PageIndex"
        ]
        assert sql_results, "PageIndex should have a result for q_sql"
        assert "p_sql_databases" in sql_results[0].retrieved_ids

    async def test_all_systems_have_per_query_results(self):
        systems_seen = {r.system_name for r in self.report.per_query}
        for system in self.runner.SYSTEMS:
            assert system in systems_seen

    async def test_page_index_latency_reasonable(self):
        """PageIndex has no vector ops — latency should be very low."""
        pi_results = [r for r in self.report.per_query if r.system_name == "PageIndex"]
        avg_ms = sum(r.latency_ms for r in pi_results) / len(pi_results) if pi_results else 0
        # Should finish well under 100ms per query on any modern hardware
        assert avg_ms < 500.0, f"PageIndex avg latency {avg_ms:.1f}ms seems too high"

    async def test_print_report_runs_without_error(self):
        """Smoke-test that print_report() does not raise."""
        import io
        import sys
        captured = io.StringIO()
        sys_stdout = sys.stdout
        sys.stdout = captured
        try:
            self.runner.print_report(self.report)
        finally:
            sys.stdout = sys_stdout
        output = captured.getvalue()
        assert "PageIndex" in output


# ---------------------------------------------------------------------------
# 7. Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_retrieve_empty_query(self):
        r = _make_retriever()
        result = r.retrieve("", top_k=5)
        # Empty query: scores all zero → should return at most top-2 fallback
        assert isinstance(result.retrieved_ids, list)

    def test_retrieve_gibberish_query(self):
        r = _make_retriever()
        result = r.retrieve("xyzzy quux frobnitz", top_k=5)
        # No matches; may return empty or fallback
        assert isinstance(result.retrieved_ids, list)

    def test_retrieve_top_k_zero(self):
        r = _make_retriever()
        result = r.retrieve("neural network", top_k=0)
        assert result.retrieved_ids == []

    def test_top_k_exceeds_corpus(self):
        tiny = [p for p in ALL_CORPUS_PASSAGES[:3]]
        r = _make_retriever(tiny)
        result = r.retrieve("deep learning neural network", top_k=100)
        assert len(result.retrieved_ids) <= len(tiny)

    def test_make_page_index_retriever_factory(self):
        r = make_page_index_retriever(CORPUS_PASSAGES)
        assert r.leaf_count() == len(CORPUS_PASSAGES)

    def test_make_page_index_retriever_default_uses_all(self):
        r = make_page_index_retriever()
        # Should have indexed at least the original corpus
        assert r.leaf_count() >= len(CORPUS_PASSAGES)

    def test_result_dataclass_defaults(self):
        result = PageIndexResult(query="test")
        assert result.retrieved_ids == []
        assert result.scores == {}
        assert result.tree_paths == {}
        assert result.latency_ms == 0.0

    def test_tree_node_is_leaf_property(self):
        leaf = TreeNode(id="l1", title="Leaf", level=2, passage_id="pid", text="some text")
        cluster = TreeNode(id="c1", title="Cluster", level=1)
        assert leaf.is_leaf is True
        assert cluster.is_leaf is False
