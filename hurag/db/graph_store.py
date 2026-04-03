"""NetworkX knowledge graph store — persisted as GraphML."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx

from hurag.models.graph import GraphEdge, GraphNode


class GraphStore:
    """In-memory NetworkX DiGraph backed by a GraphML file.

    Nodes carry GraphNode fields as attributes.
    Edges carry GraphEdge fields as attributes.
    """

    def __init__(self, graph_path: str):
        self._path = graph_path
        self._g: nx.DiGraph = nx.DiGraph()

    def load(self) -> None:
        """Load graph from disk, or start with empty graph."""
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        if os.path.exists(self._path):
            try:
                self._g = nx.read_graphml(self._path)
            except Exception:
                self._g = nx.DiGraph()
        else:
            self._g = nx.DiGraph()

    def save(self) -> None:
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        nx.write_graphml(self._g, self._path)

    # ── Node operations ───────────────────────────────────────────────────────

    def get_node(self, node_id: str) -> Optional[GraphNode]:
        if node_id not in self._g.nodes:
            return None
        return self._attrs_to_node(node_id, self._g.nodes[node_id])

    def upsert_node(self, node: GraphNode) -> None:
        if node.id in self._g.nodes:
            existing = self._g.nodes[node.id]
            # Merge note_ids and document_ids
            old_notes = self._parse_list(existing.get("note_ids", ""))
            old_docs = self._parse_list(existing.get("document_ids", ""))
            merged_notes = list(dict.fromkeys(old_notes + node.note_ids))
            merged_docs = list(dict.fromkeys(old_docs + node.document_ids))
            self._g.nodes[node.id].update({
                "label": node.label,
                "node_type": node.node_type,
                "note_ids": "|".join(merged_notes),
                "document_ids": "|".join(merged_docs),
                "mention_count": existing.get("mention_count", 1) + 1,
                "importance": node.importance,
            })
        else:
            self._g.add_node(
                node.id,
                label=node.label,
                node_type=node.node_type,
                note_ids="|".join(node.note_ids),
                document_ids="|".join(node.document_ids),
                mention_count=node.mention_count,
                importance=node.importance,
            )

    def add_note_to_node(self, node_id: str, note_id: str) -> None:
        if node_id in self._g.nodes:
            existing = self._g.nodes[node_id]
            notes = self._parse_list(existing.get("note_ids", ""))
            if note_id not in notes:
                notes.append(note_id)
                self._g.nodes[node_id]["note_ids"] = "|".join(notes)
                self._g.nodes[node_id]["mention_count"] = len(notes)

    def get_note_ids_for_node(self, node_id: str) -> List[str]:
        if node_id not in self._g.nodes:
            return []
        return self._parse_list(self._g.nodes[node_id].get("note_ids", ""))

    # ── Edge operations ───────────────────────────────────────────────────────

    def upsert_edge(self, edge: GraphEdge) -> None:
        # Ensure both nodes exist
        for nid in (edge.source_id, edge.target_id):
            if nid not in self._g.nodes:
                self._g.add_node(
                    nid,
                    label=nid,
                    node_type="concept",
                    note_ids="",
                    document_ids="",
                    mention_count=1,
                    importance=0.5,
                )

        if self._g.has_edge(edge.source_id, edge.target_id):
            existing = self._g[edge.source_id][edge.target_id]
            old_notes = self._parse_list(existing.get("note_ids", ""))
            merged = list(dict.fromkeys(old_notes + edge.note_ids))
            # Increase weight by averaging
            old_w = existing.get("weight", 1.0)
            new_w = (old_w + edge.weight) / 2.0
            self._g[edge.source_id][edge.target_id].update({
                "predicate": edge.predicate,
                "weight": new_w,
                "note_ids": "|".join(merged),
            })
        else:
            self._g.add_edge(
                edge.source_id,
                edge.target_id,
                predicate=edge.predicate,
                weight=edge.weight,
                note_ids="|".join(edge.note_ids),
            )

    # ── Traversal helpers ─────────────────────────────────────────────────────

    def neighbors(
        self, node_id: str, min_edge_weight: float = 0.3
    ) -> List[Tuple[str, float]]:
        """Return (neighbor_id, edge_weight) for all neighbors (both directions)."""
        if node_id not in self._g.nodes:
            return []
        result = []
        for nbr in set(self._g.successors(node_id)) | set(self._g.predecessors(node_id)):
            w = 0.0
            if self._g.has_edge(node_id, nbr):
                w = max(w, self._g[node_id][nbr].get("weight", 0))
            if self._g.has_edge(nbr, node_id):
                w = max(w, self._g[nbr][node_id].get("weight", 0))
            if w >= min_edge_weight:
                result.append((nbr, w))
        return result

    def get_subgraph_for_d3(
        self, min_mentions: int = 1, limit: int = 500
    ) -> Dict[str, Any]:
        """Return D3-compatible {nodes, links} representation."""
        nodes = []
        for nid, attrs in self._g.nodes(data=True):
            mc = attrs.get("mention_count", 1)
            if mc >= min_mentions:
                nodes.append({
                    "id": nid,
                    "label": attrs.get("label", nid),
                    "node_type": attrs.get("node_type", "concept"),
                    "mention_count": mc,
                    "importance": attrs.get("importance", 0.5),
                })
        # Limit by importance
        nodes.sort(key=lambda n: -n["importance"])
        nodes = nodes[:limit]
        node_ids = {n["id"] for n in nodes}

        links = []
        for src, tgt, attrs in self._g.edges(data=True):
            if src in node_ids and tgt in node_ids:
                links.append({
                    "source": src,
                    "target": tgt,
                    "predicate": attrs.get("predicate", "RELATED_TO"),
                    "weight": attrs.get("weight", 1.0),
                })

        return {"nodes": nodes, "links": links}

    def search_nodes(self, query: str, limit: int = 20) -> List[Dict[str, Any]]:
        q = query.lower()
        results = []
        for nid, attrs in self._g.nodes(data=True):
            label = attrs.get("label", nid).lower()
            if q in label or q in nid.lower():
                results.append({
                    "id": nid,
                    "label": attrs.get("label", nid),
                    "node_type": attrs.get("node_type", "concept"),
                    "mention_count": attrs.get("mention_count", 1),
                })
        results.sort(key=lambda n: -n["mention_count"])
        return results[:limit]

    def get_node_with_edges(self, node_id: str) -> Optional[Dict[str, Any]]:
        node = self.get_node(node_id)
        if not node:
            return None
        edges = []
        for src, tgt, attrs in self._g.edges(data=True):
            if src == node_id or tgt == node_id:
                edges.append({
                    "source": src,
                    "target": tgt,
                    "predicate": attrs.get("predicate", "RELATED_TO"),
                    "weight": attrs.get("weight", 1.0),
                })
        return {"node": node.model_dump(), "edges": edges}

    def remove_document_nodes(self, document_id: str) -> None:
        """Remove nodes exclusively referenced by this document."""
        to_remove = []
        for nid, attrs in self._g.nodes(data=True):
            doc_ids = self._parse_list(attrs.get("document_ids", ""))
            if doc_ids == [document_id]:
                to_remove.append(nid)
            elif document_id in doc_ids:
                # Partial — just remove the document reference
                doc_ids.remove(document_id)
                self._g.nodes[nid]["document_ids"] = "|".join(doc_ids)
        self._g.remove_nodes_from(to_remove)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_list(value: Any) -> List[str]:
        if not value:
            return []
        if isinstance(value, list):
            return value
        return [v for v in str(value).split("|") if v]

    def _attrs_to_node(self, node_id: str, attrs: dict) -> GraphNode:
        return GraphNode(
            id=node_id,
            label=attrs.get("label", node_id),
            node_type=attrs.get("node_type", "concept"),
            note_ids=self._parse_list(attrs.get("note_ids", "")),
            document_ids=self._parse_list(attrs.get("document_ids", "")),
            mention_count=attrs.get("mention_count", 1),
            importance=attrs.get("importance", 0.5),
        )

    @property
    def node_count(self) -> int:
        return self._g.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self._g.number_of_edges()
