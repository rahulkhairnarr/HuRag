import * as d3 from "d3";
import { useCallback, useEffect, useRef } from "react";
import type { GraphLink, GraphNode } from "../../types";

const NODE_COLOR: Record<string, string> = {
  concept: "#6366f1",   // indigo
  entity: "#f59e0b",    // amber
  topic: "#10b981",     // emerald
  document: "#3b82f6",  // blue
};

interface UseD3GraphOptions {
  nodes: GraphNode[];
  links: GraphLink[];
  activeNodeIds?: Set<string>;
  onNodeClick?: (node: GraphNode) => void;
  width: number;
  height: number;
}

export function useD3Graph({
  nodes,
  links,
  activeNodeIds = new Set(),
  onNodeClick,
  width,
  height,
}: UseD3GraphOptions) {
  const svgRef = useRef<SVGSVGElement>(null);
  const simulationRef = useRef<d3.Simulation<GraphNode, GraphLink> | null>(null);

  const radiusScale = useCallback(
    (mentionCount: number) => {
      const max = Math.max(...nodes.map((n) => n.mention_count), 1);
      return d3.scaleSqrt().domain([1, max]).range([6, 24])(mentionCount);
    },
    [nodes]
  );

  useEffect(() => {
    if (!svgRef.current || nodes.length === 0) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    // Zoom/pan container
    const g = svg.append("g");
    svg.call(
      d3.zoom<SVGSVGElement, unknown>()
        .scaleExtent([0.1, 4])
        .on("zoom", (event) => g.attr("transform", event.transform))
    );

    // Arrow markers for directed edges
    svg
      .append("defs")
      .append("marker")
      .attr("id", "arrow")
      .attr("viewBox", "0 -5 10 10")
      .attr("refX", 20)
      .attr("refY", 0)
      .attr("markerWidth", 6)
      .attr("markerHeight", 6)
      .attr("orient", "auto")
      .append("path")
      .attr("d", "M0,-5L10,0L0,5")
      .attr("fill", "#6b7280");

    // Deep-clone nodes/links so D3 can mutate them
    const simNodes: GraphNode[] = nodes.map((n) => ({ ...n }));
    const simLinks: GraphLink[] = links.map((l) => ({
      ...l,
      source: typeof l.source === "string" ? l.source : (l.source as GraphNode).id,
      target: typeof l.target === "string" ? l.target : (l.target as GraphNode).id,
    }));

    const simulation = d3
      .forceSimulation<GraphNode>(simNodes)
      .force(
        "link",
        d3
          .forceLink<GraphNode, GraphLink>(simLinks)
          .id((d) => d.id)
          .distance(80)
      )
      .force("charge", d3.forceManyBody().strength(-280))
      .force("center", d3.forceCenter(width / 2, height / 2))
      .force("collision", d3.forceCollide<GraphNode>().radius((d) => radiusScale(d.mention_count) + 4));

    simulationRef.current = simulation;

    // Links
    const link = g
      .append("g")
      .attr("class", "links")
      .selectAll("line")
      .data(simLinks)
      .join("line")
      .attr("stroke", "#374151")
      .attr("stroke-width", (d) => Math.max(0.5, (d.weight as number) * 2))
      .attr("marker-end", "url(#arrow)");

    // Edge labels (only for high-weight edges to avoid clutter)
    const edgeLabel = g
      .append("g")
      .selectAll("text")
      .data(simLinks.filter((l) => (l.weight as number) > 0.6))
      .join("text")
      .attr("font-size", 9)
      .attr("fill", "#6b7280")
      .attr("text-anchor", "middle")
      .text((d) => d.predicate);

    // Node groups
    const nodeGroup = g
      .append("g")
      .attr("class", "nodes")
      .selectAll<SVGGElement, GraphNode>("g")
      .data(simNodes)
      .join("g")
      .attr("cursor", "pointer")
      .call(
        d3
          .drag<SVGGElement, GraphNode>()
          .on("start", (event, d) => {
            if (!event.active) simulation.alphaTarget(0.3).restart();
            d.fx = d.x;
            d.fy = d.y;
          })
          .on("drag", (event, d) => {
            d.fx = event.x;
            d.fy = event.y;
          })
          .on("end", (event, d) => {
            if (!event.active) simulation.alphaTarget(0);
            d.fx = null;
            d.fy = null;
          })
      )
      .on("click", (_event, d) => onNodeClick?.(d));

    // Circle
    nodeGroup
      .append("circle")
      .attr("r", (d) => radiusScale(d.mention_count))
      .attr("fill", (d) => NODE_COLOR[d.node_type] ?? "#6366f1")
      .attr("fill-opacity", 0.85)
      .attr("stroke", (d) => (activeNodeIds.has(d.id) ? "#fff" : "transparent"))
      .attr("stroke-width", (d) => (activeNodeIds.has(d.id) ? 2.5 : 0));

    // Active pulse ring
    nodeGroup
      .filter((d) => activeNodeIds.has(d.id))
      .append("circle")
      .attr("r", (d) => radiusScale(d.mention_count) + 6)
      .attr("fill", "none")
      .attr("stroke", "#a5b4fc")
      .attr("stroke-width", 1.5)
      .attr("opacity", 0.6);

    // Labels
    nodeGroup
      .append("text")
      .attr("dy", (d) => radiusScale(d.mention_count) + 12)
      .attr("text-anchor", "middle")
      .attr("font-size", 11)
      .attr("fill", "#d1d5db")
      .text((d) => d.label.slice(0, 24));

    // Tooltip title
    nodeGroup.append("title").text((d) => `${d.label}\n${d.node_type} · ${d.mention_count} mentions`);

    // Tick
    simulation.on("tick", () => {
      link
        .attr("x1", (d) => (d.source as GraphNode).x ?? 0)
        .attr("y1", (d) => (d.source as GraphNode).y ?? 0)
        .attr("x2", (d) => (d.target as GraphNode).x ?? 0)
        .attr("y2", (d) => (d.target as GraphNode).y ?? 0);

      edgeLabel
        .attr(
          "x",
          (d) => (((d.source as GraphNode).x ?? 0) + ((d.target as GraphNode).x ?? 0)) / 2
        )
        .attr(
          "y",
          (d) => (((d.source as GraphNode).y ?? 0) + ((d.target as GraphNode).y ?? 0)) / 2
        );

      nodeGroup.attr("transform", (d) => `translate(${d.x ?? 0},${d.y ?? 0})`);
    });

    return () => {
      simulation.stop();
    };
  }, [nodes, links, activeNodeIds, onNodeClick, width, height, radiusScale]);

  return svgRef;
}
