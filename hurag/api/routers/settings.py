"""Settings endpoints — inspect and update runtime configuration."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from hurag.api.dependencies import get_settings
from hurag.api.schemas.requests import SettingsUpdateRequest
from hurag.api.schemas.responses import SettingsResponse
from hurag.config import Settings, get_settings

router = APIRouter(prefix="/settings", tags=["Settings"])


@router.get("", response_model=SettingsResponse)
async def get_current_settings(settings: Settings = Depends(get_settings)):
    return SettingsResponse(
        llm_provider=settings.llm_provider,
        anthropic_model=settings.anthropic_model,
        openai_model=settings.openai_model,
        embedding_provider=settings.embedding_provider,
        local_embedding_model=settings.local_embedding_model,
        retrieval_top_k=settings.retrieval_top_k,
        graph_hops=settings.graph_hops,
        use_reranker=settings.use_reranker,
    )
