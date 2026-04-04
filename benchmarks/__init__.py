"""HuRag benchmark suite.

Compares three retrieval strategies:
  - Baseline RAG    : raw source-text embeddings, vector search only
  - HuRag Vector    : enriched-note embeddings, no graph traversal
  - HuRag Full      : enriched-note embeddings + graph BFS expansion

Usage (quick smoke-run without a real LLM / embedder):
    pytest tests/test_benchmark.py -v

Usage (full comparison with printed report):
    python -m benchmarks.runner
"""
