"""Keyword-based deterministic embedder for benchmark testing.

Produces 64-dimensional embeddings by matching keyword patterns to specific
dimensions.  No ML model or network access is required.

The embeddings are semantically structured so that related passages (neural
networks ↔ backpropagation ↔ gradient descent) have higher cosine similarity
than unrelated ones (ML ↔ SQL).  This makes the benchmark meaningful without
a real sentence-transformer model.

Usage:
    embedder = KeywordEmbedder()
    vec = embedder.embed_one("neural network backpropagation")
    vecs = embedder.embed(["text one", "text two"])
"""

from __future__ import annotations

import math
import re
from typing import List


# ---------------------------------------------------------------------------
# Keyword → dimension mapping
# Each pattern activates one or more dimensions; overlapping dimensions
# encode semantic proximity between related topics.
# ---------------------------------------------------------------------------

_KEYWORD_MAP: List[tuple] = [
    # ── Neural network cluster (dims 0-7) ────────────────────────────────────
    (r"\bneural\b",              [0, 1]),
    (r"\bnetwork\b",             [0, 2]),
    (r"\bdeep.?learning\b",      [0, 1, 3]),
    (r"\bperceptron\b",          [0, 4]),
    (r"\bneuron\b",              [0, 5]),
    (r"\bhidden.?layer\b|\blayer\b", [0, 6]),
    (r"\bweight(s)?\b",          [0, 7]),

    # ── Machine learning cluster (dims 1, 8-14) ───────────────────────────────
    (r"\bmachine.?learning\b|\bml\b", [1, 8]),
    (r"\bsupervis",              [1, 9]),
    (r"\btrain(ing)?\b",         [1, 3, 10]),
    (r"\bmodel\b",               [1, 11]),
    (r"\bclassif",               [1, 12]),
    (r"\bpredict",               [1, 13]),
    (r"\bfeature(s)?\b",         [1, 14]),

    # ── Backpropagation / gradient cluster (dims 3, 15-22) ───────────────────
    (r"\bbackprop",              [3, 15, 16]),
    (r"\bgradient(s)?\b",        [16, 17]),
    (r"\bdescent\b",             [16, 18]),
    (r"\bloss.?function\b|\bloss\b", [15, 19]),
    (r"\berror\b|\bresidual\b",  [15, 20]),
    (r"\bderivative\b|\bpartial\b", [15, 21]),
    (r"\bchain.?rule\b",         [15, 16, 22]),

    # ── Optimisation cluster (dims 17, 23-28) ────────────────────────────────
    (r"\boptim",                 [17, 23]),
    (r"\bconverg",               [17, 24]),
    (r"\blearning.?rate\b|\blr\b", [17, 25]),
    (r"\bmomentum\b",            [17, 26]),
    (r"\badam\b|\bsgd\b|\brmsprop\b", [17, 27]),
    (r"\bschedul",               [25, 28]),

    # ── Overfitting / regularisation cluster (dims 29-35) ────────────────────
    (r"\boverfit",               [29, 30]),
    (r"\bregulari",              [29, 31]),
    (r"\bdropout\b",             [29, 32]),
    (r"\bpenalt",                [29, 33]),
    (r"\bl1\b|\bl2\b",           [29, 34]),
    (r"\bgenerali",              [29, 35]),

    # ── Transformer / attention cluster (dims 36-41) ─────────────────────────
    (r"\btransformer\b",         [36, 37]),
    (r"\battention\b",           [37, 38]),
    (r"\bself.?attention\b|\bmulti.?head\b", [37, 39]),
    (r"\bencoder\b|\bdecoder\b", [36, 40]),
    (r"\bembed",                 [36, 41]),

    # ── Activation functions cluster (dims 42-47) ─────────────────────────────
    (r"\bactivation\b",          [42, 43]),
    (r"\brelu\b",                [43, 44]),
    (r"\bsigmoid\b",             [43, 45]),
    (r"\btanh\b",                [43, 46]),
    (r"\bsoftmax\b",             [43, 47]),
    (r"\bnon.?linear",           [42, 47]),

    # ── Database / SQL cluster (dims 48-55) ──────────────────────────────────
    (r"\bdatabase\b|\bdb\b",     [48, 49]),
    (r"\bsql\b",                 [48, 50]),
    (r"\brelational\b",          [48, 51]),
    (r"\bquer(y|ies)\b",         [48, 52]),
    (r"\btable\b",               [49, 53]),
    (r"\bschema\b",              [49, 54]),
    (r"\bindex\b|\bindexe",      [49, 55]),

    # ── Python / programming cluster (dims 56-63) ─────────────────────────────
    (r"\bpython\b",              [56, 57]),
    (r"\bfunction\b",            [57, 58]),
    (r"\bclass\b",               [57, 59]),
    (r"\bobject\b",              [57, 60]),
    (r"\bmethod\b",              [57, 61]),
    (r"\bvariable\b",            [56, 62]),
    (r"\balgorithm\b",           [56, 63]),
]

DIM = 64


def _embed_text(text: str) -> List[float]:
    vec = [0.0] * DIM
    text_lower = text.lower()
    for pattern, dims in _KEYWORD_MAP:
        if re.search(pattern, text_lower):
            for d in dims:
                vec[d] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class KeywordEmbedder:
    """Deterministic keyword-based embedder for tests and benchmarks.

    Interface matches LocalEmbedder so it can be substituted anywhere a
    real embedder is expected.
    """

    dim: int = DIM

    def embed_one(self, text: str) -> List[float]:
        return _embed_text(text)

    def embed(self, texts: List[str], **_kwargs) -> List[List[float]]:
        return [_embed_text(t) for t in texts]
