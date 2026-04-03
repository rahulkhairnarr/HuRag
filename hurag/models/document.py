"""Source document and chunk data models."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class SourceDocument(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    source_type: str  # "pdf" | "url" | "text" | "markdown" | "code"
    source_path: str  # file path or URL
    content_hash: str  # SHA-256 of raw content (for dedup)
    total_chunks: int = 0
    status: str = "pending"  # pending|chunking|noting|indexing|done|error
    error_message: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: dict = Field(default_factory=dict)  # PDF author, URL domain, etc.


class Chunk(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str
    index: int
    text: str
    char_start: int = 0
    char_end: int = 0
    page_number: Optional[int] = None  # PDFs only
    heading_path: Optional[str] = None  # e.g. "Chapter 3 > Section 2"
