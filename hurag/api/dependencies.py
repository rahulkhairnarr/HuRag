"""FastAPI dependency injection — resolves shared singletons via app.state."""

from __future__ import annotations

from fastapi import Request

from hurag.config import Settings
from hurag.db.graph_store import GraphStore
from hurag.db.sqlite import SQLiteDB
from hurag.db.vector_store import VectorStore
from hurag.ingestion.pipeline import IngestPipeline
from hurag.retrieval.retriever import HybridRetriever


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_db(request: Request) -> SQLiteDB:
    return request.app.state.db


def get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store


def get_graph_store(request: Request) -> GraphStore:
    return request.app.state.graph_store


def get_pipeline(request: Request) -> IngestPipeline:
    return request.app.state.pipeline


def get_retriever(request: Request) -> HybridRetriever:
    return request.app.state.retriever
