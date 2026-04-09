# RAG + Agentic Demo — FastAPI + Inngest + Mistral + ChromaDB

A fully working demonstration of **event-driven, tool-based agentic orchestration** using
[Inngest](https://www.inngest.com/) as the workflow backbone.

The project extends a multi-agent research pipeline with a complete
**Retrieval-Augmented Generation (RAG)** system — PDF ingestion and query answering —
where every logical operation is modelled as an independent, retryable **Inngest step**.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                          FastAPI  (port 8000)                        │
│                                                                       │
│  POST /research ──────────────────────────────────────────────────┐  │
│  POST /ingest   ──────────────────────────────────────────────┐   │  │
│  POST /query    ──────────────────────────────────────────┐   │   │  │
│  GET  /namespaces/{ns}                                    │   │   │  │
└───────────────────────────────────────────────────────────┼───┼───┼──┘
        send Inngest event                                  │   │   │
                                                            ▼   ▼   ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  Inngest Dev Server  (port 8288)                      │
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  pdf-ingestion-pipeline   (event: pdf/uploaded)              │    │
│  │                                                               │    │
│  │  Step 1: handle-file   ──► Tool 1: FileHandler               │    │
│  │  Step 2: parse-pdf     ──► Tool 2: PDFParser (pymupdf4llm)   │    │
│  │  Step 3: chunk-text    ──► Tool 3: TextChunker               │    │
│  │  Step 4: gen-embeddings──► Tool 4: EmbeddingGenerator        │    │
│  │  Step 5: write-vs      ──► Tool 5: VectorStoreWriter         │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  rag-query-pipeline       (event: query/requested)           │    │
│  │                                                               │    │
│  │  Step 1: preprocess-query ──► Tool 1: QueryPreprocessor      │    │
│  │  Step 2: retrieve-chunks  ──► Tool 2: Retriever              │    │
│  │  Step 3: build-context    ──► Tool 3: ContextBuilder         │    │
│  │  Step 4: generate-answer  ──► Tool 4: LLMGenerator           │    │
│  │  Step 5: format-response  ──► Tool 5: ResponseFormatter      │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  research-pipeline        (event: agent/research.requested)  │    │
│  │  [original pipeline — unchanged]                              │    │
│  │                                                               │    │
│  │  Step 1: plan-query    ──► Planner Agent                     │    │
│  │  Step N: research-N    ──► Researcher Agent  (×N)            │    │
│  │  Step N+1: summarize   ──► Summarizer Agent                  │    │
│  └─────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
                              │
                     each tool calls
                              │
                    ┌─────────┴──────────┐
                    │                    │
             Mistral API          ChromaDB (local)
          (chat + embeddings)   (persistent vector store)
```

---

## Project Structure

```
rag-demo/
├── main.py                              # FastAPI app + all endpoints
├── config.py                            # Centralised settings (reads .env)
├── requirements.txt
├── .env.example
│
├── agents/                              # Original research pipeline agents
│   ├── llm_client.py                    # Shared Mistral wrapper (chat + embed)
│   ├── planner.py
│   ├── researcher.py
│   └── summarizer.py
│
├── tools/                               # RAG tools — independently testable
│   │
│   │   ── Ingestion tools ──
│   ├── file_handler.py                  # Tool 1: validate + store PDF
│   ├── pdf_parser.py                    # Tool 2: extract text (pymupdf4llm)
│   ├── text_chunker.py                  # Tool 3: sliding-window chunking
│   ├── embedding_generator.py           # Tool 4: batch embed (Mistral)
│   ├── vector_store_writer.py           # Tool 5: upsert → ChromaDB
│   │
│   │   ── Query tools ──
│   ├── query_preprocessor.py            # Tool 1: clean/normalise query
│   ├── retriever.py                     # Tool 2: embed query + vector search
│   ├── context_builder.py               # Tool 3: format hits → prompt block
│   ├── llm_generator.py                 # Tool 4: RAG completion (Mistral)
│   └── response_formatter.py            # Tool 5: assemble final response
│
├── inngest_functions/                   # Inngest workflow definitions
│   ├── research_pipeline.py             # Original multi-agent pipeline
│   ├── ingestion_pipeline.py            # 5-step PDF ingestion workflow
│   └── query_pipeline.py                # 5-step RAG query workflow
│
├── storage/
│   └── chroma/                          # ChromaDB persisted data (auto-created)
└── uploads/                             # Uploaded PDFs (auto-created)
```

---

## Setup

### 1. Prerequisites

- Python 3.10+
- A [Mistral API key](https://console.mistral.ai/)
- Node.js (for the Inngest CLI)

### 2. Install Python dependencies

```bash
cd rag-demo
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env — set MISTRAL_API_KEY at minimum
```

Key variables in `.env`:

| Variable | Default | Description |
|---|---|---|
| `MISTRAL_API_KEY` | *(required)* | Your Mistral API key |
| `UPLOAD_DIR` | `uploads` | Where PDFs are stored |
| `CHROMA_PERSIST_DIR` | `storage/chroma` | ChromaDB data directory |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks |
| `TOP_K` | `5` | Chunks retrieved per query |

### 4. Start the Inngest Dev Server

```bash
# Install once
npm install -g inngest-cli

# Start the dev server (keep this running)
inngest dev
```

The Dev Server runs at **http://localhost:8288** — this is where you watch
every step execute in real time.

### 5. Start the FastAPI app

```bash
INNGEST_DEV=1 uvicorn main:app --reload
```

The API runs at **http://localhost:8000**.  
Interactive docs: **http://localhost:8000/docs**

---

## Usage

### Ingest a PDF

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@/path/to/your/document.pdf" \
  -F "namespace=my-docs"
```

Response:
```json
{
  "status": "accepted",
  "message": "PDF 'document.pdf' queued for ingestion into namespace 'my-docs'. Watch step-by-step progress at http://localhost:8288.",
  "event_id": "01J...",
  "namespace": "my-docs",
  "filename": "document.pdf",
  "size_bytes": 204800
}
```

Open **http://localhost:8288** and watch all 5 steps execute with full logs,
timing, and per-step input/output.

### Verify ingestion

```bash
curl http://localhost:8000/namespaces/my-docs
```

```json
{
  "namespace": "my-docs",
  "chunk_count": 42,
  "status": "ready"
}
```

### Query the documents

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the main conclusions of the paper?",
    "namespace": "my-docs",
    "top_k": 5
  }'
```

The query pipeline triggers in Inngest.  Check the Dev Server for the full
result including sources, distances, and the generated answer.

### Original research pipeline (unchanged)

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main differences between transformer and RNN architectures?"}'
```

---

## How Inngest Orchestration Works

### Event-driven triggers

Each workflow is triggered by a named event:

| Event | Workflow |
|---|---|
| `pdf/uploaded` | `pdf-ingestion-pipeline` |
| `query/requested` | `rag-query-pipeline` |
| `agent/research.requested` | `research-pipeline` |

### Durable steps

Every `step.run(...)` call in an Inngest function is a **durable step**:

- Steps execute sequentially by default.
- If a step throws an exception, Inngest retries **only that step** — the
  upstream completed steps are never re-executed.
- Completed step outputs are persisted so they survive process restarts.

This means: if the Mistral embedding API times out on Step 4, the PDF is
**not** re-parsed and re-chunked. Only Step 4 is retried.

### Retry configuration

```python
@client.create_function(
    fn_id="pdf-ingestion-pipeline",
    trigger=inngest.TriggerEvent(event="pdf/uploaded"),
    retries=3,          # ← whole-function retry budget
)
```

Each step also inherits per-step retry behaviour from the Inngest SDK.

### Observability

Every step's input, output, duration, and any errors are visible in the
Inngest Dev Server at **http://localhost:8288**.  No additional logging
infrastructure required for development.

---

## Tool Design Principles

Each tool in `tools/` follows the same contract:

```
Input  → plain Python values (str, list[dict], bytes, …)
Output → a plain dict that is JSON-serialisable
Side effects → clearly documented (file write, DB upsert, API call)
Logging → one INFO line at start and one at end, DEBUG for internals
```

This makes every tool **independently testable** without Inngest:

```python
# test_text_chunker.py
from tools.text_chunker import chunk_text

result = chunk_text("Some long document text...", file_id="test", namespace="test")
assert result["chunk_count"] > 0
assert all("embedding" not in c for c in result["chunks"])  # embeddings not yet added
```

---

## Swapping Components

### Different vector database

Replace `VectorStore` in `tools/vector_store_writer.py`.  The class exposes
`.upsert(embedded_chunks)` and `.query(vector, top_k)` — implement those two
methods for any vector DB (Qdrant, Weaviate, Pinecone, pgvector, …) and no
other file needs to change.

### Different embedding model

Change `MISTRAL_EMBED_MODEL` in `.env` or update `agents/llm_client.py` to
call a different provider.  The `embed(texts)` function signature is stable.

### Different LLM

Change `MISTRAL_CHAT_MODEL` in `.env` or update `agents/llm_client.py`.

---

## Optional Enhancements (pre-wired for extension)

| Feature | Where to add |
|---|---|
| **Parallel chunk embedding** | Use `step.parallel` in `ingestion_pipeline.py` to fan out embedding batches |
| **Metadata filtering** | Pass `where={"file_id": "abc"}` to `retrieve()` in `query_pipeline.py` |
| **Multiple namespaces** | Already supported — pass `namespace=` to both `/ingest` and `/query` |
| **Document deletion** | Add `store._collection.delete(where={"file_id": ...})` in a new endpoint |
| **Streaming answers** | Replace `chat()` with a streaming Mistral call in `llm_generator.py` |


### ADDING FOR PGVECTOR SUPPORT MUST RUN IN POWERSHELL
docker run -d `
  --name pgvector-test `
  -e POSTGRES_PASSWORD=postgres `
  -e POSTGRES_DB=ragdb `
  -p 5433:5432 `
  pgvector/pgvector:pg16