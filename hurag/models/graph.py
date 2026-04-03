"""Knowledge graph node and edge models (stored as NetworkX attributes)."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class GraphNode(BaseModel):
    """A concept, entity, or topic node in the knowledge graph."""

    id: str  # slugified concept name e.g. "neural-network"
    label: str  # display name e.g. "Neural Network"
    node_type: str = "concept"  # "concept" | "entity" | "topic" | "document"
    note_ids: List[str] = Field(default_factory=list)  # notes that mention this node
    document_ids: List[str] = Field(default_factory=list)
    mention_count: int = 1
    importance: float = 0.5  # averaged from linked notes


class GraphEdge(BaseModel):
    """A directed semantic relationship edge between two graph nodes."""

    source_id: str
    target_id: str
    # IS_A | PART_OF | CAUSES | CONTRASTS_WITH | RELATED_TO | ENABLES | PRECEDES
    predicate: str = "RELATED_TO"
    weight: float = 1.0  # confidence * frequency
    note_ids: List[str] = Field(default_factory=list)  # notes that evidence this edge
