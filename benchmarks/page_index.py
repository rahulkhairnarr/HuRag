"""PageIndex retriever — hierarchical tree-indexed, vectorless retrieval.

Implements the core idea from VectifyAI's PageIndex:
  https://github.com/VectifyAI/PageIndex

  Instead of flat embedding-based search, build a **hierarchical tree index**
  from the document corpus and navigate it through keyword/concept reasoning.
  No vector database or embedding model is required at retrieval time.

Key differences from vector RAG:
  - No vector similarity for retrieval — structural tree navigation instead
  - Preserves document / topic hierarchy in the index
  - Returns interpretable tree paths alongside results
  - Prunes irrelevant branches early (cluster-first scoring)
  - Title + concept scores weighted above raw body text scores

Tree structure for a corpus:
    RootNode (collection)
    ├── ClusterNode ("ML Training & Optimisation")
    │   ├── SectionNode ("Gradient Descent")       ← maps to a passage
    │   ├── SectionNode ("Backpropagation")
    │   └── SectionNode ("Loss Functions")
    ├── ClusterNode ("Neural Architectures")
    │   ├── SectionNode ("Neural Networks")
    │   └── SectionNode ("Transformer")
    └── ...

Navigation (two-phase, mirrors PageIndex Phase-2A → Phase-2C):
  Phase 1  Score all cluster titles + concepts against query → select top-N clusters
  Phase 2  Within selected clusters score leaf/section nodes → select top-K
  Phase 3  Optional sibling-expansion: pull in siblings of strong leaf hits
  Phase 4  Return passage IDs ranked by composite score + tree path metadata

Usage (standalone, no async)::

    from benchmarks.page_index import PageIndexRetriever
    from benchmarks.dataset import CORPUS_PASSAGES
    from benchmarks.embedder import KeywordEmbedder   # only used for query tokenisation

    retriever = PageIndexRetriever()
    retriever.build_tree(CORPUS_PASSAGES)

    result = retriever.retrieve("How does gradient descent optimise a neural network?", top_k=5)
    for pid, score, path in zip(result.retrieved_ids, result.scores.values(), result.tree_paths.values()):
        print(f"{score:.3f}  {' > '.join(path):<50}  {pid}")
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Tree data structures
# ---------------------------------------------------------------------------

@dataclass
class TreeNode:
    """A node in the PageIndex hierarchical tree.

    Cluster nodes (``is_leaf=False``) represent topic groups; leaf nodes hold
    the actual passage content and map back to a ``CorpusPassage`` id.
    """

    id: str
    title: str
    level: int          # 0=root, 1=cluster, 2=section/leaf
    concepts: List[str] = field(default_factory=list)
    summary: str = ""   # short description used for cluster nodes
    text: str = ""      # full body text (leaf nodes only)
    children: List["TreeNode"] = field(default_factory=list)
    parent_id: Optional[str] = None
    passage_id: Optional[str] = None  # CorpusPassage.id for leaf nodes

    @property
    def is_leaf(self) -> bool:
        return self.level >= 2 and bool(self.passage_id)


@dataclass
class PageIndexResult:
    """Result from a single PageIndex retrieval call."""

    query: str
    retrieved_ids: List[str] = field(default_factory=list)   # passage IDs, ranked
    scores: Dict[str, float] = field(default_factory=dict)   # passage_id → score
    tree_paths: Dict[str, List[str]] = field(default_factory=dict)  # passage_id → path
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Static cluster definitions — simulates the LLM-generated tree index
# ---------------------------------------------------------------------------
# In production PageIndex, an LLM would read the full document and output
# this JSON tree automatically.  For the deterministic benchmark we define
# the cluster → passage mapping statically, but the *retrieval logic*
# (scoring, pruning, ranking) is fully general.

# Each entry: (cluster_id, cluster_title, cluster_summary, cluster_concepts,
#              list-of-passage-ids that belong to this cluster)
_STATIC_CLUSTERS: List[Tuple[str, str, str, List[str], List[str]]] = [
    (
        "cluster_training_optim",
        "Training & Optimisation",
        "How neural networks learn: backpropagation, gradient-based optimisation, "
        "loss functions, and learning-rate scheduling.",
        ["backpropagation", "gradient descent", "optimisation", "loss function",
         "learning rate", "training", "gradient", "weight update"],
        ["p_backpropagation", "p_gradient_descent", "p_loss_functions", "p_learning_rate"],
    ),
    (
        "cluster_architectures",
        "Neural Network Architectures",
        "Types of neural networks: feedforward networks, transformers, and their "
        "core components (activations, attention).",
        ["neural network", "transformer", "architecture", "deep learning",
         "activation function", "self-attention", "encoder", "decoder"],
        ["p_neural_network", "p_transformer", "p_activation_functions"],
    ),
    (
        "cluster_generalisation",
        "Generalisation & Regularisation",
        "Preventing overfitting and improving model generalisation: dropout, "
        "L1/L2 regularisation, and early stopping.",
        ["overfitting", "regularisation", "dropout", "generalisation",
         "validation loss", "penalty", "early stopping"],
        ["p_overfitting"],
    ),
    (
        "cluster_databases",
        "Databases & Query Languages",
        "Relational databases, SQL querying, indexing, and data retrieval.",
        ["SQL", "database", "relational", "query", "table", "index",
         "foreign key", "referential integrity"],
        ["p_sql_databases"],
    ),
    (
        "cluster_programming",
        "Programming Languages & Tooling",
        "General-purpose programming: Python syntax, libraries, and the ML ecosystem.",
        ["Python", "programming", "function", "class", "library", "numpy",
         "pandas", "scikit-learn"],
        ["p_python_basics"],
    ),
    # ----- Hierarchical "Deep Learning Guide" clusters ----------------------
    (
        "cluster_dl_architectures",
        "DL Guide: Neural Architectures",
        "Overview of deep learning architectures: MLPs, CNNs, RNNs, recurrent "
        "sequential models, convolutional networks, and vanishing gradient solutions.",
        ["deep learning", "architecture", "MLP", "CNN", "RNN", "convolutional",
         "recurrent", "multi-layer perceptron", "neural network",
         "sequential", "vanishing gradient", "LSTM", "GRU", "feedforward",
         "image recognition", "time series"],
        ["p_dl_intro", "p_dl_mlp", "p_dl_cnn", "p_dl_rnn"],
    ),
    (
        "cluster_dl_training",
        "DL Guide: Training Methodology",
        "Systematic deep learning training: optimisation choices, regularisation, "
        "overfitting prevention, dropout, weight decay, and data augmentation.",
        ["training", "optimisation", "regularisation", "overfitting", "learning rate",
         "batch size", "epochs", "momentum", "dropout", "weight decay",
         "generalisation", "early stopping", "data augmentation"],
        ["p_dl_optimization", "p_dl_regularization"],
    ),
    (
        "cluster_dl_evaluation",
        "DL Guide: Model Evaluation",
        "How to evaluate deep learning models: metrics, cross-validation, benchmarks.",
        ["evaluation", "metrics", "accuracy", "precision", "recall",
         "F1", "cross-validation", "AUC", "ROC", "benchmark"],
        ["p_dl_evaluation", "p_dl_metrics", "p_dl_crossval"],
    ),
]


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> set:
    """Lower-case word tokens from a string."""
    return set(re.findall(r"\b[a-z][a-z0-9\-]*\b", text.lower()))


def _concept_tokens(concepts: List[str]) -> set:
    """Union of all tokens across a list of concept phrases."""
    tokens: set = set()
    for c in concepts:
        tokens.update(_tokenize(c))
    return tokens


def _score_against_query(
    title: str,
    concepts: List[str],
    summary: str,
    text: str,
    query_tokens: set,
) -> float:
    """Compute a relevance score for a node against a query token set.

    Weights (inspired by PageIndex's title-first reasoning):
      title hits   × 4.0   — strongest signal; mirrors LLM reasoning about
                              section headings before reading body
      concept hits × 2.5   — structured metadata, high precision
      summary hits × 1.5   — short, curated description
      text hits    × 0.3   — raw body; penalised to avoid long-text bias
    """
    if not query_tokens:
        return 0.0

    title_score    = len(_tokenize(title) & query_tokens) * 4.0
    concept_score  = len(_concept_tokens(concepts) & query_tokens) * 2.5
    summary_score  = len(_tokenize(summary) & query_tokens) * 1.5
    # For leaf text, count unique matching tokens (not total occurrences) to
    # keep scoring comparable regardless of passage length.
    text_score     = len(_tokenize(text) & query_tokens) * 0.3

    return title_score + concept_score + summary_score + text_score


# ---------------------------------------------------------------------------
# PageIndexRetriever
# ---------------------------------------------------------------------------

class PageIndexRetriever:
    """Hierarchical tree-index retriever — no vector embeddings needed.

    Build phase (``build_tree``):
      Groups passages into semantic clusters (simulating the LLM-generated
      JSON tree that PageIndex produces from a full document).

    Retrieval phase (``retrieve``):
      1. Score every cluster node's title + concepts + summary against the
         query → select the top ``cluster_beam`` clusters.
      2. Within selected clusters, score leaf nodes → collect candidates.
      3. Optionally pull in siblings of the top-scoring leaf if sibling
         concepts overlap with the query (cross-reference expansion).
      4. Rank all candidates, return top-K with tree paths.
    """

    def __init__(
        self,
        cluster_beam: int = 3,
        sibling_expansion: bool = True,
        sibling_threshold: float = 0.3,
    ):
        """
        Args:
            cluster_beam:        How many clusters to explore per query.
            sibling_expansion:   Whether to expand to sibling leaves of the
                                 top-scoring leaf (analogous to PageIndex
                                 cross-reference navigation).
            sibling_threshold:   Minimum score fraction (relative to best
                                 sibling) to include a sibling.
        """
        self._cluster_beam = cluster_beam
        self._sibling_expansion = sibling_expansion
        self._sibling_threshold = sibling_threshold

        self._root: Optional[TreeNode] = None
        self._clusters: List[TreeNode] = []
        self._passage_to_leaf: Dict[str, TreeNode] = {}  # passage_id → leaf node

    # ── Build ─────────────────────────────────────────────────────────────────

    def build_tree(self, passages) -> None:
        """Build the hierarchical tree index from a list of CorpusPassage objects.

        Uses ``_STATIC_CLUSTERS`` to map passages into the predefined topic
        hierarchy.  Any passage not covered by a static cluster is placed in
        an "Uncategorised" fallback cluster.
        """
        self._passage_to_leaf = {}
        self._clusters = []

        passage_map = {p.id: p for p in passages}

        root = TreeNode(id="root", title="Document Collection", level=0,
                        summary="All indexed passages.")
        self._root = root

        claimed_ids: set = set()

        for cluster_id, title, summary, concepts, passage_ids in _STATIC_CLUSTERS:
            # Only include clusters whose passages are actually in the corpus
            matching = [pid for pid in passage_ids if pid in passage_map]
            if not matching:
                continue

            cluster_node = TreeNode(
                id=cluster_id,
                title=title,
                level=1,
                summary=summary,
                concepts=concepts,
                parent_id="root",
            )

            for pid in matching:
                p = passage_map[pid]
                leaf = TreeNode(
                    id=f"leaf_{pid}",
                    title=p.title,
                    level=2,
                    concepts=p.concepts,
                    text=p.text,
                    summary=p.text[:200],
                    passage_id=pid,
                    parent_id=cluster_id,
                )
                cluster_node.children.append(leaf)
                self._passage_to_leaf[pid] = leaf
                claimed_ids.add(pid)

            root.children.append(cluster_node)
            self._clusters.append(cluster_node)

        # Fallback cluster for any uncovered passages
        uncovered = [p for p in passages if p.id not in claimed_ids]
        if uncovered:
            fallback = TreeNode(
                id="cluster_misc",
                title="Miscellaneous",
                level=1,
                summary="Passages not fitting any primary topic cluster.",
                concepts=[],
                parent_id="root",
            )
            for p in uncovered:
                leaf = TreeNode(
                    id=f"leaf_{p.id}",
                    title=p.title,
                    level=2,
                    concepts=p.concepts,
                    text=p.text,
                    summary=p.text[:200],
                    passage_id=p.id,
                    parent_id="cluster_misc",
                )
                fallback.children.append(leaf)
                self._passage_to_leaf[p.id] = leaf
            root.children.append(fallback)
            self._clusters.append(fallback)

    # ── Retrieve ──────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 5) -> PageIndexResult:
        """Navigate the tree to find the most relevant passages.

        Returns a ``PageIndexResult`` with:
          - ``retrieved_ids``  Passage IDs ranked best-first.
          - ``scores``         Composite relevance score per passage ID.
          - ``tree_paths``     Human-readable navigation path per passage.
        """
        if self._root is None:
            raise RuntimeError("Call build_tree() before retrieve()")

        t0 = time.perf_counter()
        query_tokens = _tokenize(query)

        # ── Phase 1: Score clusters ──────────────────────────────────────────
        cluster_scores: List[Tuple[float, TreeNode]] = []
        for cluster in self._clusters:
            score = _score_against_query(
                cluster.title, cluster.concepts, cluster.summary, "", query_tokens
            )
            cluster_scores.append((score, cluster))

        cluster_scores.sort(key=lambda x: -x[0])

        # Select top-N clusters (always include clusters with score > 0)
        top_clusters = [
            (score, node)
            for score, node in cluster_scores[:self._cluster_beam]
            if score > 0.0
        ]
        # If nothing scores, fall back to top-2 by score
        if not top_clusters and cluster_scores:
            top_clusters = cluster_scores[:2]

        # ── Phase 2: Score leaves within selected clusters ───────────────────
        candidate_scores: Dict[str, float] = {}  # passage_id → score

        for cluster_score, cluster in top_clusters:
            for leaf in cluster.children:
                if not leaf.passage_id:
                    continue
                leaf_score = _score_against_query(
                    leaf.title, leaf.concepts, leaf.summary, leaf.text, query_tokens
                )
                # Composite: leaf score + weighted cluster score
                composite = leaf_score + cluster_score * 0.5
                candidate_scores[leaf.passage_id] = composite

        # ── Phase 3: Sibling expansion ───────────────────────────────────────
        if self._sibling_expansion and candidate_scores:
            best_pid = max(candidate_scores, key=lambda x: candidate_scores[x])
            best_leaf = self._passage_to_leaf.get(best_pid)

            if best_leaf and best_leaf.parent_id:
                parent = self._get_cluster(best_leaf.parent_id)
                if parent:
                    best_score = candidate_scores[best_pid]
                    threshold = best_score * self._sibling_threshold
                    for sibling in parent.children:
                        if (
                            sibling.passage_id
                            and sibling.passage_id not in candidate_scores
                        ):
                            sibling_score = _score_against_query(
                                sibling.title,
                                sibling.concepts,
                                sibling.summary,
                                sibling.text,
                                query_tokens,
                            )
                            if sibling_score >= threshold:
                                candidate_scores[sibling.passage_id] = sibling_score

        # ── Phase 4: Rank and return top-K ───────────────────────────────────
        ranked = sorted(candidate_scores.items(), key=lambda x: -x[1])[:top_k]

        retrieved_ids = [pid for pid, _ in ranked]
        scores = {pid: score for pid, score in ranked}
        tree_paths = {
            pid: self._build_path(pid)
            for pid in retrieved_ids
        }

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return PageIndexResult(
            query=query,
            retrieved_ids=retrieved_ids,
            scores=scores,
            tree_paths=tree_paths,
            latency_ms=latency_ms,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_cluster(self, cluster_id: str) -> Optional[TreeNode]:
        for c in self._clusters:
            if c.id == cluster_id:
                return c
        return None

    def _build_path(self, passage_id: str) -> List[str]:
        """Return the navigation path as a list of node titles."""
        leaf = self._passage_to_leaf.get(passage_id)
        if not leaf:
            return [passage_id]
        cluster = self._get_cluster(leaf.parent_id or "")
        parts = []
        if cluster:
            parts.append(cluster.title)
        parts.append(leaf.title)
        return parts

    # ── Inspection helpers (useful for debugging / tests) ────────────────────

    def cluster_count(self) -> int:
        return len(self._clusters)

    def leaf_count(self) -> int:
        return len(self._passage_to_leaf)

    def tree_summary(self) -> str:
        """Pretty-print the tree structure."""
        lines = [f"[root] Document Collection ({self.cluster_count()} clusters)"]
        for cluster in self._clusters:
            lines.append(f"  ├─ [{cluster.id}] {cluster.title} ({len(cluster.children)} passages)")
            for leaf in cluster.children:
                lines.append(f"  │    └─ {leaf.title}  ({leaf.passage_id})")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Factory helper (mirrors make_baseline_retriever API)
# ---------------------------------------------------------------------------

def make_page_index_retriever(passages=None) -> PageIndexRetriever:
    """Create a PageIndexRetriever and optionally build the tree immediately.

    Args:
        passages: Optional list of ``CorpusPassage`` objects.  If provided the
                  tree is built before returning.

    Returns:
        A ready-to-use ``PageIndexRetriever``.
    """
    from benchmarks.dataset import CORPUS_PASSAGES

    retriever = PageIndexRetriever()
    retriever.build_tree(passages if passages is not None else CORPUS_PASSAGES)
    return retriever
