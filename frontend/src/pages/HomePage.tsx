import { useEffect, useRef, useState } from "react";
import { getGraph } from "../api/client";
import MindMap from "../components/MindMap/MindMap";
import QueryPanel from "../components/Query/QueryPanel";
import { useQueryStore } from "../store/queryStore";
import type { GraphLink, GraphNode } from "../types";

export default function HomePage() {
  const [graphData, setGraphData] = useState<{ nodes: GraphNode[]; links: GraphLink[] }>({
    nodes: [],
    links: [],
  });
  const { graphNodesUsed } = useQueryStore();
  const containerRef = useRef<HTMLDivElement>(null);
  const [mapSize, setMapSize] = useState({ w: 500, h: 400 });

  useEffect(() => {
    getGraph({ limit: 200 })
      .then((d) => setGraphData(d))
      .catch(console.error);
  }, []);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      setMapSize({ w: el.clientWidth, h: el.clientHeight });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const activeIds = new Set(graphNodesUsed);

  return (
    <div className="flex h-full gap-4 p-4 min-h-0">
      {/* Left: Query */}
      <div className="flex-1 min-w-0 flex flex-col min-h-0">
        <QueryPanel />
      </div>

      {/* Right: Mini mind map */}
      <div ref={containerRef} className="w-96 flex-shrink-0 rounded-xl overflow-hidden">
        <MindMap
          nodes={graphData.nodes}
          links={graphData.links}
          activeNodeIds={activeIds}
          width={mapSize.w}
          height={mapSize.h}
        />
      </div>
    </div>
  );
}
