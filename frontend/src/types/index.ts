// TypeScript mirrors of backend Pydantic schemas

export interface JobResponse {
  id: string;
  document_id: string | null;
  status: "queued" | "running" | "done" | "error";
  progress_pct: number;
  current_step: string;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface IngestResponse {
  job_id: string | null;
  document_id: string;
  status: string;
}

export interface DocumentResponse {
  id: string;
  title: string;
  source_type: string;
  source_path: string;
  total_chunks: number;
  status: string;
  error_message: string | null;
  created_at: string;
  metadata: Record<string, unknown>;
}

export interface Relationship {
  subject: string;
  predicate: string;
  obj: string;
  confidence: number;
}

export interface NoteResponse {
  id: string;
  document_id: string;
  chunk_id: string;
  chunk_index: number;
  title: string;
  summary: string;
  key_facts: string[];
  context_note: string;
  concepts: string[];
  relationships: Relationship[];
  importance_score: number;
  source_text: string;
  graph_node_ids: string[];
}

export interface QueryNoteResult {
  id: string;
  title: string;
  summary: string;
  source_text: string;
  importance_score: number;
  score: number;
  document_id: string;
  chunk_index: number;
  graph_node_ids: string[];
}

export interface QueryResponse {
  query: string;
  answer: string;
  notes: QueryNoteResult[];
  graph_nodes_used: string[];
}

// Graph / Mind Map
export interface GraphNode {
  id: string;
  label: string;
  node_type: "concept" | "entity" | "topic" | "document";
  mention_count: number;
  importance: number;
  // D3 simulation fields (added at runtime)
  x?: number;
  y?: number;
  vx?: number;
  vy?: number;
  fx?: number | null;
  fy?: number | null;
}

export interface GraphLink {
  source: string | GraphNode;
  target: string | GraphNode;
  predicate: string;
  weight: number;
}

export interface GraphResponse {
  nodes: GraphNode[];
  links: GraphLink[];
}

export interface GraphNodeDetail {
  node: GraphNode & { note_ids: string[] };
  edges: Array<{ source: string; target: string; predicate: string; weight: number }>;
  notes: Array<{
    id: string;
    title: string;
    summary: string;
    document_id: string;
    importance_score: number;
  }>;
}

export interface SettingsResponse {
  llm_provider: string;
  anthropic_model: string;
  openai_model: string;
  embedding_provider: string;
  local_embedding_model: string;
  retrieval_top_k: number;
  graph_hops: number;
  use_reranker: boolean;
}
