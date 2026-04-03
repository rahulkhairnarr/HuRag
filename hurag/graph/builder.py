"""Graph builder — extracts nodes/edges from a RetrievalNote and merges into the
knowledge graph stored in GraphStore.

Each concept in note.concepts becomes a node.
Each relationship in note.relationships becomes a directed edge.
"""

from __future__ import annotations

import re
from typing import List

from slugify import slugify

from hurag.db.graph_store import GraphStore
from hurag.models.graph import GraphEdge, GraphNode
from hurag.models.note import RetrievalNote


def _node_id(concept: str) -> str:
    """Stable, URL-safe node ID from a concept name."""
    return slugify(concept, max_length=80, separator="-")


class GraphBuilder:
    """Integrates a RetrievalNote into the knowledge graph."""

    def __init__(self, graph_store: GraphStore):
        self._store = graph_store

    def integrate_note(self, note: RetrievalNote) -> List[str]:
        """Add/update graph nodes and edges from a note.

        Returns the list of node_ids that reference this note.
        """
        node_ids: List[str] = []

        # 1. Create/update a node for each concept
        for concept in note.concepts:
            if not concept.strip():
                continue
            nid = _node_id(concept)
            if not nid:
                continue

            existing = self._store.get_node(nid)
            if existing:
                self._store.add_note_to_node(nid, note.id)
                # Add document to node
                existing_docs = existing.document_ids
                if note.document_id not in existing_docs:
                    existing_docs.append(note.document_id)
                    import networkx  # noqa: F401 — access store's graph directly
                    if nid in self._store._g.nodes:
                        old_docs = self._store._parse_list(
                            self._store._g.nodes[nid].get("document_ids", "")
                        )
                        if note.document_id not in old_docs:
                            old_docs.append(note.document_id)
                            self._store._g.nodes[nid]["document_ids"] = "|".join(old_docs)
            else:
                node = GraphNode(
                    id=nid,
                    label=concept,
                    node_type=self._classify_concept(concept),
                    note_ids=[note.id],
                    document_ids=[note.document_id],
                    mention_count=1,
                    importance=note.importance_score,
                )
                self._store.upsert_node(node)

            node_ids.append(nid)

        # 2. Create/update edges from relationships
        for rel in note.relationships:
            src_id = _node_id(rel.subject)
            tgt_id = _node_id(rel.obj)
            if not src_id or not tgt_id or src_id == tgt_id:
                continue

            edge = GraphEdge(
                source_id=src_id,
                target_id=tgt_id,
                predicate=rel.predicate,
                weight=rel.confidence,
                note_ids=[note.id],
            )
            self._store.upsert_edge(edge)

            # Ensure both endpoint nodes are tracked
            for nid in (src_id, tgt_id):
                if nid not in node_ids:
                    node_ids.append(nid)
                if nid not in self._store._g.nodes:
                    # Create a minimal node for subjects/objects found in relationships
                    self._store.upsert_node(GraphNode(
                        id=nid,
                        label=rel.subject if nid == src_id else rel.obj,
                        node_type="concept",
                        note_ids=[note.id],
                        document_ids=[note.document_id],
                    ))

        return node_ids

    def _classify_concept(self, concept: str) -> str:
        """Heuristic: classify concept as entity, topic, or generic concept."""
        # Proper nouns / product names / orgs → entity
        if re.search(r"[A-Z][a-z]+[A-Z]", concept):  # CamelCase
            return "entity"
        if concept[0].isupper() and " " not in concept:
            return "entity"
        # Multi-word with capitals → topic
        if any(w[0].isupper() for w in concept.split()[1:]):
            return "topic"
        return "concept"
