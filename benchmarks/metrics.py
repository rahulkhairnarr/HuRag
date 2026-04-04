"""Retrieval and answer quality metrics for the HuRag benchmark.

All functions are pure Python — no additional dependencies required.

Retrieval metrics (information-retrieval standard):
    precision_at_k   — fraction of top-K retrieved that are relevant
    recall_at_k      — fraction of all relevant items found in top-K
    mrr              — mean reciprocal rank of the first relevant result
    ndcg_at_k        — normalised discounted cumulative gain at K
    hit_rate_at_k    — 1 if any relevant item appears in top-K (binary)

Answer quality metrics:
    rouge_l          — F1 of longest common subsequence (word-level)
    token_overlap_f1 — unigram overlap (F1) between generated and reference

Aggregate helpers:
    compute_retrieval_metrics  — returns a dict of all retrieval metrics
    compute_answer_metrics     — returns a dict of answer quality metrics
    aggregate_results          — averages per-query metrics across a question set
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of the top-K retrieved items that are relevant.

    Args:
        retrieved: Ordered list of retrieved item IDs (best first).
        relevant:  Set of ground-truth relevant item IDs.
        k:         Cut-off rank.

    Returns:
        Float in [0, 1].
    """
    if k <= 0:
        return 0.0
    relevant_set = set(relevant)
    top_k = list(retrieved)[:k]
    hits = sum(1 for r in top_k if r in relevant_set)
    return hits / k


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of all relevant items that appear in the top-K retrieved.

    Args:
        retrieved: Ordered list of retrieved item IDs (best first).
        relevant:  Set of ground-truth relevant item IDs.
        k:         Cut-off rank.

    Returns:
        Float in [0, 1].  Returns 1.0 if *relevant* is empty.
    """
    if not relevant:
        return 1.0
    relevant_set = set(relevant)
    top_k = list(retrieved)[:k]
    hits = sum(1 for r in top_k if r in relevant_set)
    return hits / len(relevant_set)


def mrr(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    """Mean Reciprocal Rank — reciprocal of the rank of the first relevant item.

    Returns 0.0 if no relevant item is retrieved.
    """
    relevant_set = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Normalised Discounted Cumulative Gain at K.

    Uses binary relevance (1 if relevant, 0 otherwise).

    Args:
        retrieved: Ordered list of retrieved item IDs (best first).
        relevant:  Set of ground-truth relevant item IDs.
        k:         Cut-off rank.

    Returns:
        Float in [0, 1].
    """
    if k <= 0 or not relevant:
        return 0.0

    relevant_set = set(relevant)
    top_k = list(retrieved)[:k]

    # Actual DCG
    dcg = 0.0
    for rank, item in enumerate(top_k, start=1):
        if item in relevant_set:
            dcg += 1.0 / math.log2(rank + 1)

    # Ideal DCG: all relevant items at top positions
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def hit_rate_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """1.0 if at least one relevant item appears in top-K, else 0.0."""
    relevant_set = set(relevant)
    return float(any(r in relevant_set for r in list(retrieved)[:k]))


def compute_retrieval_metrics(
    retrieved: Sequence[str],
    relevant: Sequence[str],
    k_values: Optional[List[int]] = None,
) -> Dict[str, float]:
    """Compute all standard retrieval metrics for a single query result.

    Args:
        retrieved:  Ordered retrieved IDs (best first).
        relevant:   Ground-truth relevant IDs.
        k_values:   List of K cut-offs to evaluate.  Defaults to [1, 3, 5, 10].

    Returns:
        Dict with keys like "precision@5", "recall@5", "mrr", "ndcg@5", etc.
    """
    if k_values is None:
        k_values = [1, 3, 5, 10]

    result: Dict[str, float] = {}
    for k in k_values:
        result[f"precision@{k}"] = precision_at_k(retrieved, relevant, k)
        result[f"recall@{k}"] = recall_at_k(retrieved, relevant, k)
        result[f"ndcg@{k}"] = ndcg_at_k(retrieved, relevant, k)
        result[f"hit@{k}"] = hit_rate_at_k(retrieved, relevant, k)
    result["mrr"] = mrr(retrieved, relevant)
    return result


# ---------------------------------------------------------------------------
# Answer quality metrics
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> List[str]:
    """Simple whitespace + punctuation tokeniser (lowercase)."""
    import re
    return re.findall(r"\b\w+\b", text.lower())


def _lcs_length(a: List[str], b: List[str]) -> int:
    """Length of the longest common subsequence of two token lists."""
    m, n = len(a), len(b)
    # Space-optimised DP: O(min(m,n)) space
    if m < n:
        a, b = b, a
        m, n = n, m
    prev = [0] * (n + 1)
    for token in a:
        curr = [0] * (n + 1)
        for j, t in enumerate(b):
            if token == t:
                curr[j + 1] = prev[j] + 1
            else:
                curr[j + 1] = max(curr[j], prev[j + 1])
        prev = curr
    return prev[n]


def rouge_l(hypothesis: str, reference: str) -> float:
    """ROUGE-L F1 score based on word-level longest common subsequence.

    Args:
        hypothesis: Generated / predicted text.
        reference:  Ground-truth reference text.

    Returns:
        Float in [0, 1].  Returns 0.0 if either string is empty.
    """
    h_tokens = _tokenize(hypothesis)
    r_tokens = _tokenize(reference)
    if not h_tokens or not r_tokens:
        return 0.0
    lcs = _lcs_length(h_tokens, r_tokens)
    precision = lcs / len(h_tokens)
    recall = lcs / len(r_tokens)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def token_overlap_f1(hypothesis: str, reference: str) -> float:
    """Unigram overlap F1 between hypothesis and reference (bag-of-words).

    Equivalent to the "token F1" metric used in SQuAD evaluation.
    """
    h_tokens = _tokenize(hypothesis)
    r_tokens = _tokenize(reference)
    if not h_tokens or not r_tokens:
        return 0.0
    h_counts: Dict[str, int] = {}
    for t in h_tokens:
        h_counts[t] = h_counts.get(t, 0) + 1
    r_counts: Dict[str, int] = {}
    for t in r_tokens:
        r_counts[t] = r_counts.get(t, 0) + 1
    common = sum(min(h_counts.get(t, 0), r_counts[t]) for t in r_counts)
    if common == 0:
        return 0.0
    precision = common / len(h_tokens)
    recall = common / len(r_tokens)
    return 2.0 * precision * recall / (precision + recall)


def compute_answer_metrics(hypothesis: str, reference: str) -> Dict[str, float]:
    """Return a dict of answer quality scores for a single (hypothesis, reference) pair."""
    return {
        "rouge_l": rouge_l(hypothesis, reference),
        "token_f1": token_overlap_f1(hypothesis, reference),
    }


# ---------------------------------------------------------------------------
# Aggregate across multiple queries
# ---------------------------------------------------------------------------

def aggregate_results(per_query: List[Dict[str, float]]) -> Dict[str, float]:
    """Average per-query metric dicts into a single summary dict.

    Args:
        per_query: List of metric dicts, one per query.

    Returns:
        Dict with the mean of each metric key across all queries.
    """
    if not per_query:
        return {}
    keys = per_query[0].keys()
    return {k: sum(d[k] for d in per_query) / len(per_query) for k in keys}
