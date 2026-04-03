# HuRag — Human-inspired RAG

> Retrieval Notes + Visual Memory Mind Maps — RAG that thinks like a human.

## What makes it different

Traditional RAG stores raw text chunks and retrieves by cosine similarity.  
HuRag does two things differently:

### 1. Retrieval Notes (not raw chunks)
Each chunk is processed by an LLM into a structured **Retrieval Note**:
- `title` — one-line concept heading
- `summary` — 2–3 sentence essence
- `key_facts` — 3–8 extracted bullet facts
- `concepts` — specific entities/technical terms
- `relationships` — typed semantic edges (CAUSES, IS_A, ENABLES…)
- `importance_score` — 0–1, used for retrieval weighting

The **note** (not the raw chunk) is what gets embedded. This makes the vector
index semantically dense rather than noisy prose.

### 2. Visual Memory (Knowledge Graph)
As notes are ingested, concepts become nodes and relationships become edges in a
**NetworkX knowledge graph**. At query time:
1. Vector search finds top-K directly relevant notes
2. **Graph BFS** (2 hops) finds associatively related notes the query didn't mention
3. Notes found by both paths get an overlap bonus
4. All notes are weighted by their `importance_score`

This mimics human associative recall — one memory triggers related memories.

---

## Architecture

```
Input (PDF / URL / Text / Code)
  ↓ Parse → Semantic Chunk → Note Generation (LLM) → Embed
  ↓ Graph Update (concepts → nodes, relationships → edges)
  ↓
[SQLite]   [ChromaDB]   [NetworkX graph.graphml]
  ↓
Query → Vector Search → Graph Expansion → Merge → LLM Answer (SSE)
  ↓
React Web App with D3.js force-directed mind map
```

---

## Quick start

### Backend

```bash
# Copy and fill in your API key(s)
cp .env.example .env
# Edit .env: set ANTHROPIC_API_KEY or OPENAI_API_KEY, choose LLM_PROVIDER

# Install dependencies (requires Python 3.11+)
pip install -e .

# Start the API server
uvicorn hurag.api.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

### Frontend

```bash
cd frontend
npm install
npm run dev
# → http://localhost:5173
```

---

## Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic` \| `openai` \| any litellm model string |
| `ANTHROPIC_API_KEY` | — | Required if using Anthropic |
| `OPENAI_API_KEY` | — | Required if using OpenAI |
| `EMBEDDING_PROVIDER` | `local` | `local` (sentence-transformers) \| `openai` |
| `LOCAL_EMBEDDING_MODEL` | `BAAI/bge-m3` | Any sentence-transformers model |
| `DATA_DIR` | `~/.hurag` | Where SQLite, ChromaDB, graph are stored |
| `RETRIEVAL_TOP_K` | `10` | Notes returned per query |
| `GRAPH_HOPS` | `2` | BFS depth for graph expansion |
| `USE_RERANKER` | `false` | Enable cross-encoder reranking |

---

## API Endpoints

```
POST /api/v1/ingest/file/sync     Upload file (PDF, text, markdown, code)
POST /api/v1/ingest/url/sync      Ingest a URL
POST /api/v1/ingest/text/sync     Ingest raw text/markdown/code

POST /api/v1/query                Full query (non-streaming)
GET  /api/v1/query/stream         SSE streaming query

GET  /api/v1/documents            List all documents
DELETE /api/v1/documents/{id}     Remove document + embeddings + graph nodes

GET  /api/v1/graph                Full D3-compatible graph {nodes, links}
GET  /api/v1/graph/node/{id}      Node detail + linked notes
GET  /api/v1/graph/neighbors/{id} Local neighbourhood subgraph

GET  /api/v1/jobs                 List ingestion jobs
GET  /api/v1/jobs/{id}            Job status

GET  /api/v1/settings             Current configuration
```

---

## Project structure

```
hurag/
  config.py             Settings (pydantic-settings, reads .env)
  models/               Pydantic data models
  db/                   SQLite, ChromaDB, NetworkX wrappers
  providers/            LiteLLM provider + local/OpenAI embedder
  parsers/              PDF, URL, text/markdown, code parsers
  chunker/              Semantic overlap chunker
  noter/                Note generation (prompts + LLM calls)
  graph/                Graph builder + BFS traversal
  ingestion/            Full pipeline orchestration
  retrieval/            Hybrid retriever + answer streaming
  api/                  FastAPI app, routes, schemas
frontend/
  src/
    components/MindMap/ D3.js force graph + node detail panel
    components/Query/   SSE streaming query panel + note cards
    components/Ingestion/ File/URL/text upload form
    pages/              Home (query+minimap), MapPage, Ingest, Documents
```
