import { useEffect, useRef, useState } from "react";
import { getGraph, searchGraph } from "../api/client";
import MindMap from "../components/MindMap/MindMap";
import type { GraphLink, GraphNode } from "../types";

export default function MapPage() {
  const [graphData, setGraphData] = useState<{ nodes: GraphNode[]; links: GraphLink[] }>({
    nodes: [],
    links: [],
  });
  const [search, setSearch] = useState("");
  const [highlightIds, setHighlightIds] = useState<Set<string>>(new Set());
  const [minMentions, setMinMentions] = useState(1);
  const containerRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 1200, h: 700 });
  const [loading, setLoading] = useState(true);

  const load = (min: number) => {
    setLoading(true);
    getGraph({ min_mentions: min, limit: 500 })
      .then((d) => setGraphData(d))
      .catch(console.error)
      .finally(() => setLoading(false));
  };

  useEffect(() => { load(minMentions); }, []);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const handleSearch = async (q: string) => {
    if (!q.trim()) { setHighlightIds(new Set()); return; }
    const res = await searchGraph(q);
    setHighlightIds(new Set(res.results.map((r) => r.id)));
  };

  return (
    <div className="flex flex-col h-full p-4 gap-3 min-h-0">
      {/* Toolbar */}
      <div className="flex items-center gap-3 flex-shrink-0">
        <h2 className="text-lg font-semibold text-white">Mind Map</h2>
        <div className="flex-1" />
        <input
          value={search}
          onChange={(e) => { setSearch(e.target.value); handleSearch(e.target.value); }}
          placeholder="Search concepts…"
          className="bg-gray-800 border border-gray-700 rounded-lg px-3 py-1.5 text-sm text-white placeholder-gray-500 focus:outline-none focus:border-indigo-500 w-52"
        />
        <label className="text-xs text-gray-400 flex items-center gap-1.5">
          Min mentions
          <input
            type="number"
            min={1}
            value={minMentions}
            onChange={(e) => {
              const v = parseInt(e.target.value, 10);
              setMinMentions(v);
              load(v);
            }}
            className="w-14 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-white focus:outline-none"
          />
        </label>
        <span className="text-xs text-gray-600">
          {graphData.nodes.length} nodes
        </span>
      </div>

      {/* Map */}
      <div ref={containerRef} className="flex-1 min-h-0 rounded-xl overflow-hidden">
        {loading ? (
          <div className="h-full flex items-center justify-center text-gray-500 text-sm">
            Loading graph…
          </div>
        ) : (
          <MindMap
            nodes={graphData.nodes}
            links={graphData.links}
            activeNodeIds={highlightIds}
            width={size.w}
            height={size.h}
          />
        )}
      </div>
    </div>
  );
}
