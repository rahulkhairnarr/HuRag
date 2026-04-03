"""FastAPI application factory with lifespan startup/shutdown."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from hurag.api.routers import documents, graph, ingest, jobs, query, settings
from hurag.config import get_settings
from hurag.db.graph_store import GraphStore
from hurag.db.sqlite import SQLiteDB
from hurag.db.vector_store import VectorStore
from hurag.ingestion.pipeline import IngestPipeline
from hurag.providers.factory import get_embedder_from_settings, get_llm_provider
from hurag.retrieval.retriever import HybridRetriever

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize all shared singletons on startup, teardown on shutdown."""
    cfg = get_settings()

    # Ensure data directory exists
    os.makedirs(os.path.expanduser(cfg.data_dir), exist_ok=True)
    logger.info("HuRag data directory: %s", cfg.resolved_data_dir)

    # SQLite
    db = SQLiteDB(cfg.sqlite_path)
    await db.init()
    logger.info("SQLite initialised: %s", cfg.sqlite_path)

    # ChromaDB vector store
    vs = VectorStore(cfg.chroma_path)
    vs.init()
    logger.info("ChromaDB initialised: %s (%d notes)", cfg.chroma_path, vs.count())

    # NetworkX knowledge graph
    gs = GraphStore(cfg.graph_path)
    gs.load()
    logger.info(
        "Graph loaded: %d nodes, %d edges", gs.node_count, gs.edge_count
    )

    # LLM provider (LiteLLM-backed — swappable via config)
    llm = get_llm_provider(cfg)
    logger.info("LLM provider: %s", cfg.llm_provider)

    # Embedder (local sentence-transformers or OpenAI)
    embedder = get_embedder_from_settings(cfg)
    logger.info("Loading embedding model: %s/%s", cfg.embedding_provider,
                cfg.local_embedding_model if cfg.embedding_provider == "local"
                else cfg.openai_embedding_model)
    if cfg.embedding_provider == "local":
        embedder.load()

    # Ingestion pipeline
    pipeline = IngestPipeline(
        settings=cfg,
        db=db,
        vector_store=vs,
        graph_store=gs,
        llm_provider=llm,
        embedder=embedder,
    )

    # Hybrid retriever
    retriever = HybridRetriever(
        db=db,
        vector_store=vs,
        graph_store=gs,
        embedder=embedder,
        llm_provider=llm,
        top_k=cfg.retrieval_top_k,
        graph_hops=cfg.graph_hops,
        use_reranker=cfg.use_reranker,
    )

    # Attach to app.state for dependency injection
    app.state.settings = cfg
    app.state.db = db
    app.state.vector_store = vs
    app.state.graph_store = gs
    app.state.pipeline = pipeline
    app.state.retriever = retriever

    logger.info("HuRag API ready")
    yield

    # Shutdown
    gs.save()
    await db.close()
    logger.info("HuRag shutdown complete")


def create_app() -> FastAPI:
    cfg = get_settings()

    app = FastAPI(
        title="HuRag API",
        description=(
            "Human-inspired RAG with Retrieval Notes and Visual Memory (Mind Maps). "
            "Ingest documents, query with hybrid vector+graph retrieval, "
            "and visualise your knowledge as an interactive mind map."
        ),
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS (allow frontend dev server)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount all routers under /api/v1
    prefix = "/api/v1"
    app.include_router(ingest.router, prefix=prefix)
    app.include_router(query.router, prefix=prefix)
    app.include_router(documents.router, prefix=prefix)
    app.include_router(graph.router, prefix=prefix)
    app.include_router(jobs.router, prefix=prefix)
    app.include_router(settings.router, prefix=prefix)

    # Serve built frontend (if it exists)
    frontend_dist = os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "dist")
    if os.path.isdir(frontend_dist):
        app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")

    return app


app = create_app()
