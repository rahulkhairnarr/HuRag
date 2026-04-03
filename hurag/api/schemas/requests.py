"""Pydantic request body schemas."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, HttpUrl


class IngestURLRequest(BaseModel):
    url: str
    title: Optional[str] = None


class IngestTextRequest(BaseModel):
    content: str
    title: str
    source_type: str = "text"  # "text" | "markdown" | "code"
    language: Optional[str] = None  # for code: "python", "javascript", etc.


class QueryRequest(BaseModel):
    query: str
    top_k: int = 10
    use_graph: bool = True
    use_reranker: bool = False
    document_id: Optional[str] = None  # restrict to a single document


class SettingsUpdateRequest(BaseModel):
    llm_provider: Optional[str] = None
    anthropic_model: Optional[str] = None
    openai_model: Optional[str] = None
    embedding_provider: Optional[str] = None
    retrieval_top_k: Optional[int] = None
    graph_hops: Optional[int] = None
    use_reranker: Optional[bool] = None
