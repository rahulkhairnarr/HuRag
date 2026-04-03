import { useEffect, useState } from "react";
import { getGraphNode } from "../../api/client";
import type { GraphNode, GraphNodeDetail } from "../../types";

interface NodeDetailProps {
  node: GraphNode;
  onClose: () => void;
}

const PREDICATE_COLOR: Record<string, string> = {
  IS_A: "bg-purple-800 text-purple-200",
  PART_OF: "bg-blue-800 text-blue-200",
  CAUSES: "bg-red-800 text-red-200",
  ENABLES: "bg-green-800 text-green-200",
  CONTRASTS_WITH: "bg-yellow-800 text-yellow-200",
  PRECEDES: "bg-orange-800 text-orange-200",
  RELATED_TO: "bg-gray-700 text-gray-300",
};

export default function NodeDetail({ node, onClose }: NodeDetailProps) {
  const [detail, setDetail] = useState<GraphNodeDetail | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    getGraphNode(node.id)
      .then(setDetail)
      .catch(console.error)
      .finally(() => setLoading(false));
  }, [node.id]);

  return (
    <div className="absolute top-0 right-0 h-full w-80 bg-gray-900 border-l border-gray-700 overflow-y-auto z-10">
      {/* Header */}
      <div className="flex items-start justify-between p-4 border-b border-gray-700 sticky top-0 bg-gray-900">
        <div>
          <p className="text-xs text-gray-400 uppercase tracking-wider">{node.node_type}</p>
          <h3 className="font-semibold text-white mt-0.5 leading-tight">{node.label}</h3>
          <p className="text-xs text-gray-500 mt-1">{node.mention_count} mentions</p>
        </div>
        <button
          onClick={onClose}
          className="text-gray-500 hover:text-white text-lg leading-none ml-2 mt-0.5"
        >
          ×
        </button>
      </div>

      {loading ? (
        <div className="p-4 text-gray-500 text-sm">Loading…</div>
      ) : detail ? (
        <div className="p-4 space-y-5">
          {/* Edges */}
          {detail.edges.length > 0 && (
            <div>
              <h4 className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-2">
                Relationships
              </h4>
              <div className="space-y-1.5">
                {detail.edges.slice(0, 8).map((e, i) => {
                  const other = e.source === node.id ? e.target : e.source;
                  const dir = e.source === node.id ? "→" : "←";
                  const cls = PREDICATE_COLOR[e.predicate] ?? PREDICATE_COLOR.RELATED_TO;
                  return (
                    <div key={i} className="flex items-center gap-2 text-xs">
                      <span className={`px-1.5 py-0.5 rounded text-[10px] font-mono ${cls}`}>
                        {e.predicate}
                      </span>
                      <span className="text-gray-400">{dir}</span>
                      <span className="text-gray-300 truncate">{other}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Linked notes */}
          {detail.notes.length > 0 && (
            <div>
              <h4 className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-2">
                Retrieval Notes ({detail.notes.length})
              </h4>
              <div className="space-y-3">
                {detail.notes.slice(0, 5).map((n) => (
                  <div key={n.id} className="bg-gray-800 rounded-lg p-3">
                    <p className="text-xs font-medium text-indigo-300 leading-tight">{n.title}</p>
                    <p className="text-xs text-gray-400 mt-1 leading-relaxed line-clamp-3">
                      {n.summary}
                    </p>
                    <div className="flex items-center justify-between mt-2">
                      <span className="text-[10px] text-gray-600">
                        importance {n.importance_score.toFixed(2)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      ) : (
        <div className="p-4 text-gray-500 text-sm">No detail available</div>
      )}
    </div>
  );
}
