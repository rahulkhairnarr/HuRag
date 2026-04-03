"""Document management endpoints."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException

from hurag.api.dependencies import get_db, get_pipeline
from hurag.api.schemas.responses import DocumentResponse, NoteResponse, RelationshipResponse
from hurag.db.sqlite import SQLiteDB
from hurag.ingestion.pipeline import IngestPipeline

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get("", response_model=List[DocumentResponse])
async def list_documents(
    status: Optional[str] = None,
    source_type: Optional[str] = None,
    page: int = 1,
    per_page: int = 20,
    db: SQLiteDB = Depends(get_db),
):
    """List all indexed documents with optional filters."""
    offset = (page - 1) * per_page
    docs = await db.list_documents(
        status=status, source_type=source_type, offset=offset, limit=per_page
    )
    return [DocumentResponse(**d.model_dump()) for d in docs]


@router.get("/{doc_id}", response_model=DocumentResponse)
async def get_document(doc_id: str, db: SQLiteDB = Depends(get_db)):
    doc = await db.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    return DocumentResponse(**doc.model_dump())


@router.get("/{doc_id}/notes", response_model=List[NoteResponse])
async def get_document_notes(doc_id: str, db: SQLiteDB = Depends(get_db)):
    doc = await db.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    notes = await db.get_notes_for_document(doc_id)
    return [
        NoteResponse(
            **{k: v for k, v in n.model_dump().items() if k != "relationships"},
            relationships=[
                RelationshipResponse(**r.model_dump()) for r in n.relationships
            ],
        )
        for n in notes
    ]


@router.delete("/{doc_id}")
async def delete_document(
    doc_id: str,
    db: SQLiteDB = Depends(get_db),
    pipeline: IngestPipeline = Depends(get_pipeline),
):
    doc = await db.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    await pipeline.delete_document(doc_id)
    return {"deleted": doc_id}
