"""Ingestion job status endpoints."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException

from hurag.api.dependencies import get_db
from hurag.api.schemas.responses import JobResponse
from hurag.db.sqlite import SQLiteDB

router = APIRouter(prefix="/jobs", tags=["Jobs"])


def _row_to_job(row: dict) -> JobResponse:
    return JobResponse(
        id=row["id"],
        document_id=row.get("document_id"),
        status=row.get("status", "unknown"),
        progress_pct=row.get("progress_pct", 0),
        current_step=row.get("current_step", ""),
        error_message=row.get("error_message"),
        created_at=str(row.get("created_at", "")),
        updated_at=str(row.get("updated_at", "")),
    )


@router.get("", response_model=List[JobResponse])
async def list_jobs(limit: int = 50, db: SQLiteDB = Depends(get_db)):
    rows = await db.list_jobs(limit=limit)
    return [_row_to_job(r) for r in rows]


@router.get("/{job_id}", response_model=JobResponse)
async def get_job(job_id: str, db: SQLiteDB = Depends(get_db)):
    row = await db.get_job(job_id)
    if not row:
        raise HTTPException(404, f"Job '{job_id}' not found")
    return _row_to_job(row)
