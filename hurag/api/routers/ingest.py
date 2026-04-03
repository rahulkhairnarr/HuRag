"""Ingestion endpoints — file upload, URL, and raw text."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, UploadFile

from hurag.api.dependencies import get_db, get_pipeline
from hurag.api.schemas.requests import IngestTextRequest, IngestURLRequest
from hurag.api.schemas.responses import IngestResponse
from hurag.db.sqlite import SQLiteDB
from hurag.ingestion.pipeline import IngestPipeline

router = APIRouter(prefix="/ingest", tags=["Ingestion"])


@router.post("/file", response_model=IngestResponse)
async def ingest_file(
    background_tasks: BackgroundTasks,
    file: UploadFile,
    title: str | None = None,
    pipeline: IngestPipeline = Depends(get_pipeline),
):
    """Upload a file (PDF, markdown, code, text) for ingestion."""
    content = await file.read()
    if not content:
        raise HTTPException(400, "Empty file")

    job_id = str(uuid.uuid4())
    doc_title = title or file.filename or "Uploaded file"

    async def _run():
        await pipeline.ingest_file(content, file.filename or "upload", title=doc_title)

    background_tasks.add_task(_run)

    # We pre-create job record so the client can poll immediately
    # The actual job_id will be assigned inside the pipeline — return provisional one
    return IngestResponse(job_id=job_id, document_id="pending", status="queued")


@router.post("/file/sync", response_model=IngestResponse)
async def ingest_file_sync(
    file: UploadFile,
    title: str | None = None,
    pipeline: IngestPipeline = Depends(get_pipeline),
):
    """Upload a file and wait for full ingestion (blocking — for small files)."""
    content = await file.read()
    if not content:
        raise HTTPException(400, "Empty file")

    result = await pipeline.ingest_file(
        content, file.filename or "upload", title=title or file.filename
    )
    return IngestResponse(**result)


@router.post("/url", response_model=IngestResponse)
async def ingest_url(
    body: IngestURLRequest,
    background_tasks: BackgroundTasks,
    pipeline: IngestPipeline = Depends(get_pipeline),
):
    """Ingest a web page by URL (background job)."""
    job_id = str(uuid.uuid4())

    async def _run():
        await pipeline.ingest_url(body.url, title=body.title)

    background_tasks.add_task(_run)
    return IngestResponse(job_id=job_id, document_id="pending", status="queued")


@router.post("/url/sync", response_model=IngestResponse)
async def ingest_url_sync(
    body: IngestURLRequest,
    pipeline: IngestPipeline = Depends(get_pipeline),
):
    """Ingest a URL and wait for completion (blocking)."""
    result = await pipeline.ingest_url(body.url, title=body.title)
    return IngestResponse(**result)


@router.post("/text", response_model=IngestResponse)
async def ingest_text(
    body: IngestTextRequest,
    background_tasks: BackgroundTasks,
    pipeline: IngestPipeline = Depends(get_pipeline),
):
    """Ingest raw text, markdown, or code (background job)."""
    job_id = str(uuid.uuid4())

    async def _run():
        await pipeline.ingest_text(
            body.content,
            title=body.title,
            source_type=body.source_type,
            language=body.language,
        )

    background_tasks.add_task(_run)
    return IngestResponse(job_id=job_id, document_id="pending", status="queued")


@router.post("/text/sync", response_model=IngestResponse)
async def ingest_text_sync(
    body: IngestTextRequest,
    pipeline: IngestPipeline = Depends(get_pipeline),
):
    """Ingest text and wait for completion (blocking)."""
    result = await pipeline.ingest_text(
        body.content,
        title=body.title,
        source_type=body.source_type,
        language=body.language,
    )
    return IngestResponse(**result)
