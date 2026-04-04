"""Query endpoints — retrieval + LLM answer generation with SSE streaming."""

from __future__ import annotations

import json
import uuid

import litellm
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse

from hurag.api.dependencies import get_db, get_retriever
from hurag.api.schemas.requests import QueryRequest
from hurag.api.schemas.responses import QueryNoteResult, QueryResponse
from hurag.db.sqlite import SQLiteDB
from hurag.retrieval.retriever import HybridRetriever

router = APIRouter(prefix="/query", tags=["Query"])


@router.post("", response_model=QueryResponse)
async def query(
    body: QueryRequest,
    retriever: HybridRetriever = Depends(get_retriever),
    db: SQLiteDB = Depends(get_db),
):
    """Retrieve relevant notes and generate a complete (non-streaming) answer."""
    result = await retriever.retrieve(
        query=body.query,
        top_k=body.top_k,
        use_graph=body.use_graph,
        document_id=body.document_id,
    )

    # Collect full answer
    answer_parts = []
    try:
        async for token in retriever.answer(body.query, result):
            answer_parts.append(token)
    except litellm.RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="LLM rate limit exceeded. Please retry later.",
        ) from exc
    answer = "".join(answer_parts)

    # Persist to query history
    query_id = str(uuid.uuid4())
    await db.save_query(query_id, body.query, [n.id for n in result.notes], answer)

    return QueryResponse(
        query=body.query,
        answer=answer,
        notes=[
            QueryNoteResult(
                id=n.id,
                title=n.title,
                summary=n.summary,
                source_text=n.source_text,
                importance_score=n.importance_score,
                score=result.scores.get(n.id, 0.0),
                document_id=n.document_id,
                chunk_index=n.chunk_index,
                graph_node_ids=n.graph_node_ids,
            )
            for n in result.notes
        ],
        graph_nodes_used=result.graph_node_ids_used,
    )


@router.get("/stream")
async def query_stream(
    q: str,
    top_k: int = 10,
    use_graph: bool = True,
    document_id: str | None = None,
    retriever: HybridRetriever = Depends(get_retriever),
):
    """SSE endpoint — streams retrieval metadata first, then LLM tokens.

    Event types:
      - "notes"  : JSON array of QueryNoteResult objects (sent once before tokens)
      - "token"  : individual LLM response token
      - "done"   : signals stream completion
    """
    if not q:
        raise HTTPException(400, "Query parameter 'q' is required")

    async def event_generator():
        result = await retriever.retrieve(
            query=q,
            top_k=top_k,
            use_graph=use_graph,
            document_id=document_id,
        )

        # Send notes metadata first
        notes_payload = [
            {
                "id": n.id,
                "title": n.title,
                "summary": n.summary,
                "importance_score": n.importance_score,
                "score": result.scores.get(n.id, 0.0),
                "document_id": n.document_id,
                "chunk_index": n.chunk_index,
                "graph_node_ids": n.graph_node_ids,
            }
            for n in result.notes
        ]
        yield {"event": "notes", "data": json.dumps({
            "notes": notes_payload,
            "graph_nodes_used": result.graph_node_ids_used,
        })}

        # Stream LLM answer tokens
        try:
            async for token in retriever.answer(q, result):
                yield {"event": "token", "data": token}
        except litellm.RateLimitError:
            yield {
                "event": "error",
                "data": json.dumps({"code": 429, "message": "LLM rate limit exceeded. Please retry later."}),
            }
            return

        yield {"event": "done", "data": ""}

    return EventSourceResponse(event_generator())
