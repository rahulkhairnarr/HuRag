"""Pydantic response schemas — TypeScript mirror types are generated from these."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class JobResponse(BaseModel):
    id: str
    document_id: Optional[str]
    status: str
    progress_pct: int
    current_step: str
    error_message: Optional[str]
    created_at: Optional[str]
    updated_at: Optional[str]


class IngestResponse(BaseModel):
    job_id: Optional[str]
    document_id: str
    status: str  # "queued" | "already_indexed"


class DocumentResponse(BaseModel):
    id: str
    title: str
    source_type: str
    source_path: str
    total_chunks: int
    status: str
    error_message: Optional[str]
    created_at: Optional[str]
    metadata: Dict[str, Any] = {}


class RelationshipResponse(BaseModel):
    subject: str
    predicate: str
    obj: str
    confidence: float


class NoteResponse(BaseModel):
    id: str
    document_id: str
    chunk_id: str
    chunk_index: int
    title: str
    summary: str
    key_facts: List[str]
    context_note: str
    concepts: List[str]
    relationships: List[RelationshipResponse]
    importance_score: float
    source_text: str
    graph_node_ids: List[str]


class QueryNoteResult(BaseModel):
    id: str
    title: str
    summary: str
    source_text: str
    importance_score: float
    score: float
    document_id: str
    chunk_index: int
    graph_node_ids: List[str]


class QueryResponse(BaseModel):
    query: str
    answer: str
    notes: List[QueryNoteResult]
    graph_nodes_used: List[str]


class GraphNodeResponse(BaseModel):
    id: str
    label: str
    node_type: str
    mention_count: int
    importance: float


class GraphResponse(BaseModel):
    nodes: List[Dict[str, Any]]
    links: List[Dict[str, Any]]


class SettingsResponse(BaseModel):
    llm_provider: str
    anthropic_model: str
    openai_model: str
    embedding_provider: str
    local_embedding_model: str
    retrieval_top_k: int
    graph_hops: int
    use_reranker: bool
