"""Global configuration via pydantic-settings — reads from .env."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List

from pydantic import field_validator, Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────────────
    llm_provider: str = "anthropic"  # "anthropic" | "openai"

    anthropic_api_key: str = ""
    anthropic_model: str = "claude-opus-4-5"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o"

    # ── Embeddings ────────────────────────────────────────────────────────────
    embedding_provider: str = "local"  # "local" | "openai"
    local_embedding_model: str = "BAAI/bge-m3"
    openai_embedding_model: str = "text-embedding-3-small"

    # ── Storage ───────────────────────────────────────────────────────────────
    data_dir: str = "~/.hurag"

    @property
    def resolved_data_dir(self) -> str:
        return os.path.expanduser(self.data_dir)

    @property
    def sqlite_path(self) -> str:
        return os.path.join(self.resolved_data_dir, "hurag.db")

    @property
    def chroma_path(self) -> str:
        return os.path.join(self.resolved_data_dir, "chroma")

    @property
    def graph_path(self) -> str:
        return os.path.join(self.resolved_data_dir, "graph.graphml")

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_target_tokens: int = 512
    chunk_overlap_tokens: int = 64
    chunk_min_tokens: int = 80
    chunk_max_tokens: int = 800

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retrieval_top_k: int = 10
    graph_hops: int = 2
    use_reranker: bool = False

    # ── API ───────────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins_str: str = "http://localhost:5173,http://localhost:3000"

    @computed_field  # type: ignore
    @property
    def cors_origins(self) -> List[str]:
        """Parse comma-separated CORS origins from environment."""
        if not self.cors_origins_str.strip():
            return ["http://localhost:5173", "http://localhost:3000"]
        return [o.strip() for o in self.cors_origins_str.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
