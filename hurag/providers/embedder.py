"""Embedding provider — local (sentence-transformers) or OpenAI.

Embedding is kept separate from the chat LLM provider so users can mix:
  e.g. Claude for generation + local embeddings (no OpenAI cost).
"""

from __future__ import annotations

import os
from typing import List, Optional

import numpy as np


class LocalEmbedder:
    """sentence-transformers embedder (runs on CPU/GPU, no API key needed)."""

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self._model_name = model_name
        self._model = None

    def load(self) -> None:
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(self._model_name)

    def embed(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        if self._model is None:
            self.load()
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]


class OpenAIEmbedder:
    """OpenAI text-embedding-3-small (or any OpenAI embedding model)."""

    def __init__(self, model: str = "text-embedding-3-small", api_key: Optional[str] = None):
        self._model = model
        self._api_key = api_key or os.getenv("OPENAI_API_KEY", "")

    def embed(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        import openai
        client = openai.OpenAI(api_key=self._api_key)
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = client.embeddings.create(model=self._model, input=batch)
            results.extend([d.embedding for d in response.data])
        return results

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]


def get_embedder(provider: str = "local", model: Optional[str] = None, **kwargs):
    """Factory: returns a LocalEmbedder or OpenAIEmbedder based on config."""
    if provider == "openai":
        return OpenAIEmbedder(model=model or "text-embedding-3-small", **kwargs)
    return LocalEmbedder(model_name=model or "BAAI/bge-m3")
