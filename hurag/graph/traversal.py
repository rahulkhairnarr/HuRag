"""Graph traversal — expands a set of seed note IDs to related notes
via BFS on the knowledge graph.

This is the core of the "Visual Memory" innovation:
  1. Vector search finds directly relevant notes (semantic match)
  2. Graph traversal finds associatively related notes (human-like recall)

Score decay: base_score * (0.85 ^ hop_distance)
Edge weight threshold: only follow edges with weight >= min_edge_weight
"""

from __future__ import annotations

from typing import Dict, List

from hurag.db.graph_store import GraphStore


class GraphTraversal:
    """BFS-based context expansion through the knowledge graph."""

    def __init__(self, graph_store: GraphStore):
        self._store = graph_store

    def expand_context(
        self,
        seed_note_ids: List[str],
        note_to_nodes: Dict[str, List[str]],  # note_id -> [node_id, ...]
        hops: int = 2,
        max_expansion: int = 30,
        min_edge_weight: float = 0.3,
        score_decay: float = 0.85,
    ) -> Dict[str, float]:
        """Return {note_id: proximity_score} for notes reachable from seeds.

        Args:
            seed_note_ids: Note IDs found by vector search (hop 0).
            note_to_nodes: Mapping of note_id -> graph_node_ids for fast lookup.
            hops: Maximum BFS depth (recommended: 2).
            max_expansion: Cap on total new notes returned.
            min_edge_weight: Minimum edge weight to traverse.
            score_decay: Score multiplier per hop (0.85 means 2-hop = 72% of direct).

        Returns:
            Dict mapping expanded note_id -> proximity_score. Does NOT include
            seed notes (those are handled separately by the retriever).
        """
        seed_set = set(seed_note_ids)

        # Collect seed graph nodes (hop 0)
        seed_nodes: Dict[str, int] = {}  # node_id -> hop_distance
        for note_id in seed_note_ids:
            for nid in note_to_nodes.get(note_id, []):
                if nid not in seed_nodes:
                    seed_nodes[nid] = 0

        # BFS over graph nodes
        visited: Dict[str, int] = dict(seed_nodes)  # node_id -> hop
        frontier = set(seed_nodes.keys())

        for hop in range(1, hops + 1):
            if not frontier:
                break
            next_frontier: set = set()
            for node_id in frontier:
                for nbr, weight in self._store.neighbors(node_id, min_edge_weight):
                    if nbr not in visited:
                        visited[nbr] = hop
                        next_frontier.add(nbr)
            frontier = next_frontier

        # Collect notes from expanded nodes (hop >= 1)
        expanded: Dict[str, float] = {}
        for node_id, hop_dist in visited.items():
            if hop_dist == 0:
                continue  # skip seed nodes
            for note_id in self._store.get_note_ids_for_node(node_id):
                if note_id not in seed_set:
                    score = score_decay ** hop_dist
                    # Take best score if reachable via multiple paths
                    expanded[note_id] = max(expanded.get(note_id, 0.0), score)

        # Sort by score descending, cap at max_expansion
        top = sorted(expanded.items(), key=lambda x: -x[1])[:max_expansion]
        return dict(top)
