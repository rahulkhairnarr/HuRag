"""Knowledge graph endpoints — serve the mind map to the frontend."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from hurag.api.dependencies import get_db, get_graph_store
from hurag.api.schemas.responses import GraphResponse
from hurag.db.graph_store import GraphStore
from hurag.db.sqlite import SQLiteDB

router = APIRouter(prefix="/graph", tags=["Graph"])


@router.get("", response_model=GraphResponse)
async def get_full_graph(
    min_mentions: int = Query(1, ge=1),
    limit: int = Query(500, ge=1, le=2000),
    graph_store: GraphStore = Depends(get_graph_store),
):
    """Return the full knowledge graph as D3-compatible {nodes, links}.

    Use min_mentions to filter out rarely-mentioned concepts.
    Use limit to cap the number of nodes for large graphs.
    """
    data = graph_store.get_subgraph_for_d3(min_mentions=min_mentions, limit=limit)
    return GraphResponse(**data)


@router.get("/search")
async def search_graph(
    q: str = Query(..., min_length=1),
    limit: int = Query(20, ge=1, le=100),
    graph_store: GraphStore = Depends(get_graph_store),
):
    """Search for graph nodes by concept name."""
    results = graph_store.search_nodes(q, limit=limit)
    return {"results": results}


@router.get("/node/{node_id}")
async def get_node(
    node_id: str,
    db: SQLiteDB = Depends(get_db),
    graph_store: GraphStore = Depends(get_graph_store),
):
    """Get a graph node with its edges and linked note summaries."""
    data = graph_store.get_node_with_edges(node_id)
    if not data:
        raise HTTPException(404, f"Node '{node_id}' not found")

    # Attach top note summaries
    note_ids = data["node"].get("note_ids", [])[:10]
    notes = await db.get_notes_by_ids(note_ids)
    data["notes"] = [
        {"id": n.id, "title": n.title, "summary": n.summary,
         "document_id": n.document_id, "importance_score": n.importance_score}
        for n in notes
    ]
    return data


@router.get("/neighbors/{node_id}")
async def get_neighbors(
    node_id: str,
    hops: int = Query(1, ge=1, le=2),
    graph_store: GraphStore = Depends(get_graph_store),
):
    """Get a subgraph of neighbors for a given node (1 or 2 hops).

    Returns D3-compatible {nodes, links} for the local neighbourhood.
    """
    if node_id not in graph_store._g.nodes:
        raise HTTPException(404, f"Node '{node_id}' not found")

    import networkx as nx

    # BFS up to `hops` levels
    if hops == 1:
        subgraph_nodes = {node_id} | set(graph_store._g.successors(node_id)) | set(graph_store._g.predecessors(node_id))
    else:
        subgraph_nodes = nx.single_source_shortest_path_length(
            graph_store._g.to_undirected(), node_id, cutoff=hops
        ).keys()

    sg = graph_store._g.subgraph(subgraph_nodes)
    nodes = [
        {
            "id": nid,
            "label": attrs.get("label", nid),
            "node_type": attrs.get("node_type", "concept"),
            "mention_count": attrs.get("mention_count", 1),
            "importance": attrs.get("importance", 0.5),
            "is_center": nid == node_id,
        }
        for nid, attrs in sg.nodes(data=True)
    ]
    links = [
        {
            "source": src,
            "target": tgt,
            "predicate": attrs.get("predicate", "RELATED_TO"),
            "weight": attrs.get("weight", 1.0),
        }
        for src, tgt, attrs in sg.edges(data=True)
    ]
    return {"nodes": nodes, "links": links, "center": node_id}
