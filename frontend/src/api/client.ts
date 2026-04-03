import type {
  DocumentResponse,
  GraphNodeDetail,
  GraphResponse,
  IngestResponse,
  JobResponse,
  NoteResponse,
  QueryNoteResult,
  QueryResponse,
  SettingsResponse,
} from "../types";

const BASE = "/api/v1";

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API error ${res.status}: ${text}`);
  }
  return res.json();
}

// ── Ingestion ─────────────────────────────────────────────────────────────────

export async function ingestFile(file: File, title?: string): Promise<IngestResponse> {
  const fd = new FormData();
  fd.append("file", file);
  if (title) fd.append("title", title);
  return json(await fetch(`${BASE}/ingest/file/sync`, { method: "POST", body: fd }));
}

export async function ingestURL(url: string, title?: string): Promise<IngestResponse> {
  return json(
    await fetch(`${BASE}/ingest/url/sync`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, title }),
    })
  );
}

export async function ingestText(
  content: string,
  title: string,
  source_type = "text",
  language?: string
): Promise<IngestResponse> {
  return json(
    await fetch(`${BASE}/ingest/text/sync`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content, title, source_type, language }),
    })
  );
}

// ── Jobs ──────────────────────────────────────────────────────────────────────

export async function getJob(jobId: string): Promise<JobResponse> {
  return json(await fetch(`${BASE}/jobs/${jobId}`));
}

export async function listJobs(): Promise<JobResponse[]> {
  return json(await fetch(`${BASE}/jobs`));
}

// ── Query ─────────────────────────────────────────────────────────────────────

export async function query(
  q: string,
  top_k = 10,
  use_graph = true
): Promise<QueryResponse> {
  return json(
    await fetch(`${BASE}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, top_k, use_graph }),
    })
  );
}

/**
 * Stream query via SSE. Calls onNotes once with note metadata, then
 * onToken for each streamed token, then onDone when finished.
 */
export function streamQuery(
  q: string,
  opts: {
    top_k?: number;
    use_graph?: boolean;
    onNotes: (notes: QueryNoteResult[], graphNodes: string[]) => void;
    onToken: (token: string) => void;
    onDone: () => void;
    onError: (err: Error) => void;
  }
): () => void {
  const params = new URLSearchParams({
    q,
    top_k: String(opts.top_k ?? 10),
    use_graph: String(opts.use_graph ?? true),
  });
  const es = new EventSource(`${BASE}/query/stream?${params}`);

  es.addEventListener("notes", (e) => {
    const data = JSON.parse(e.data);
    opts.onNotes(data.notes, data.graph_nodes_used);
  });
  es.addEventListener("token", (e) => opts.onToken(e.data));
  es.addEventListener("done", () => {
    es.close();
    opts.onDone();
  });
  es.onerror = (e) => {
    es.close();
    opts.onError(new Error("SSE stream error"));
  };

  return () => es.close();
}

// ── Documents ─────────────────────────────────────────────────────────────────

export async function listDocuments(params?: {
  status?: string;
  source_type?: string;
  page?: number;
}): Promise<DocumentResponse[]> {
  const p = new URLSearchParams();
  if (params?.status) p.set("status", params.status);
  if (params?.source_type) p.set("source_type", params.source_type);
  if (params?.page) p.set("page", String(params.page));
  return json(await fetch(`${BASE}/documents?${p}`));
}

export async function getDocument(docId: string): Promise<DocumentResponse> {
  return json(await fetch(`${BASE}/documents/${docId}`));
}

export async function getDocumentNotes(docId: string): Promise<NoteResponse[]> {
  return json(await fetch(`${BASE}/documents/${docId}/notes`));
}

export async function deleteDocument(docId: string): Promise<void> {
  await fetch(`${BASE}/documents/${docId}`, { method: "DELETE" });
}

// ── Graph ─────────────────────────────────────────────────────────────────────

export async function getGraph(params?: {
  min_mentions?: number;
  limit?: number;
}): Promise<GraphResponse> {
  const p = new URLSearchParams();
  if (params?.min_mentions) p.set("min_mentions", String(params.min_mentions));
  if (params?.limit) p.set("limit", String(params.limit));
  return json(await fetch(`${BASE}/graph?${p}`));
}

export async function getGraphNode(nodeId: string): Promise<GraphNodeDetail> {
  return json(await fetch(`${BASE}/graph/node/${encodeURIComponent(nodeId)}`));
}

export async function getGraphNeighbors(
  nodeId: string,
  hops = 1
): Promise<GraphResponse & { center: string }> {
  return json(
    await fetch(`${BASE}/graph/neighbors/${encodeURIComponent(nodeId)}?hops=${hops}`)
  );
}

export async function searchGraph(
  q: string
): Promise<{ results: Array<{ id: string; label: string; node_type: string; mention_count: number }> }> {
  return json(await fetch(`${BASE}/graph/search?q=${encodeURIComponent(q)}`));
}

// ── Settings ──────────────────────────────────────────────────────────────────

export async function getSettings(): Promise<SettingsResponse> {
  return json(await fetch(`${BASE}/settings`));
}
