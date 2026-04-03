import { useRef, useState } from "react";
import type { GraphLink, GraphNode } from "../../types";
import { useD3Graph } from "./useD3Graph";
import NodeDetail from "./NodeDetail";

interface MindMapProps {
  nodes: GraphNode[];
  links: GraphLink[];
  activeNodeIds?: Set<string>;
  width?: number;
  height?: number;
}

export default function MindMap({
  nodes,
  links,
  activeNodeIds = new Set(),
  width = 900,
  height = 600,
}: MindMapProps) {
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  const svgRef = useD3Graph({
    nodes,
    links,
    activeNodeIds,
    onNodeClick: setSelectedNode,
    width,
    height,
  });

  const legend = [
    { type: "concept", color: "#6366f1", label: "Concept" },
    { type: "entity", color: "#f59e0b", label: "Entity" },
    { type: "topic", color: "#10b981", label: "Topic" },
    { type: "document", color: "#3b82f6", label: "Document" },
  ];

  return (
    <div ref={containerRef} className="relative w-full h-full bg-gray-950 rounded-xl overflow-hidden">
      {nodes.length === 0 ? (
        <div className="absolute inset-0 flex items-center justify-center text-gray-500 text-sm">
          <div className="text-center">
            <div className="text-4xl mb-3">🧠</div>
            <p className="font-medium">No knowledge graph yet</p>
            <p className="text-xs mt-1">Ingest documents to build your mind map</p>
          </div>
        </div>
      ) : (
        <>
          <svg
            ref={svgRef}
            width={width}
            height={height}
            className="w-full h-full"
            style={{ background: "transparent" }}
          />

          {/* Legend */}
          <div className="absolute bottom-3 left-3 flex gap-3 bg-gray-900/80 backdrop-blur px-3 py-2 rounded-lg">
            {legend.map((l) => (
              <div key={l.type} className="flex items-center gap-1.5 text-xs text-gray-300">
                <span
                  className="w-3 h-3 rounded-full"
                  style={{ background: l.color }}
                />
                {l.label}
              </div>
            ))}
          </div>

          {/* Node count */}
          <div className="absolute top-3 right-3 text-xs text-gray-500 bg-gray-900/60 px-2 py-1 rounded">
            {nodes.length} nodes · {links.length} edges
          </div>
        </>
      )}

      {/* Node detail panel */}
      {selectedNode && (
        <NodeDetail
          node={selectedNode}
          onClose={() => setSelectedNode(null)}
        />
      )}
    </div>
  );
}
