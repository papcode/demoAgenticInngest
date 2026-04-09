"""
main.py — FastAPI application entry point

Endpoints
---------
POST /research          Original multi-agent research pipeline (fire-and-forget)
POST /ingest            Upload a PDF → triggers the 5-step ingestion pipeline
POST /query             RAG query → triggers the 5-step query pipeline (sync wait)
GET  /namespaces/{ns}   Inspect a vector store collection (chunk count)
GET  /health            Health check

Inngest integration
-------------------
The app registers three Inngest functions at startup and exposes the Inngest
webhook at POST /api/inngest.  Both pipelines run inside the Inngest Dev Server
when INNGEST_DEV=1 is set.

Start the stack:
    npx inngest-cli@latest dev          # terminal 1 — Inngest Dev Server
    INNGEST_DEV=1 uvicorn main:app --reload   # terminal 2 — FastAPI
"""

import asyncio
import base64
import logging
import os
import sys

import inngest
import inngest.fast_api
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from result_store import wait_for_result


# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ── Inngest client ─────────────────────────────────────────────────────────────
inngest_client = inngest.Inngest(
    app_id="rag-demo",
    is_production=os.getenv("INNGEST_DEV", "1") != "1",
    logger=logging.getLogger("inngest"),
)

# ── Register Inngest functions ────────────────────────────────────────────────
from inngest_functions.research_pipeline import register as register_research
from inngest_functions.ingestion_pipeline import register as register_ingestion
from inngest_functions.query_pipeline import register as register_query

research_fn = register_research(inngest_client)
ingestion_fn = register_ingestion(inngest_client)
query_fn = register_query(inngest_client)

INNGEST_FUNCTIONS = [research_fn, ingestion_fn, query_fn]

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG + Agentic Demo",
    description=(
        "Multi-agent research pipeline **and** a tool-based RAG pipeline, "
        "both orchestrated by Inngest."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount the Inngest webhook — Inngest Dev Server POSTs step results here
inngest.fast_api.serve(app, inngest_client, INNGEST_FUNCTIONS)


# ── Pydantic models ───────────────────────────────────────────────────────────

class ResearchRequest(BaseModel):
    query: str


class QueryRequest(BaseModel):
    query: str
    namespace: str = "default"
    top_k: int | None = None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "app": "rag-demo"}


# ── Original research pipeline ────────────────────────────────────────────────

@app.post("/research")
async def trigger_research(body: ResearchRequest):
    """
    Fire-and-forget: send a research query through the multi-agent pipeline.
    Watch progress at http://localhost:8288.
    """
    events = await inngest_client.send(
        inngest.Event(
            name="agent/research.requested",
            data={"query": body.query},
        )
    )
    return {
        "status": "accepted",
        "message": "Pipeline triggered. Open the Inngest Dev Server at http://localhost:8288 to follow the run.",
        "event_id": events[0].id if events else None,
    }


# ── RAG: PDF ingestion ────────────────────────────────────────────────────────

@app.post("/ingest")
async def ingest_pdf(
    file: UploadFile = File(..., description="PDF file to ingest"),
    namespace: str = Form(default="default", description="Collection namespace"),
):
    """
    Upload a PDF.  Triggers the 5-step ingestion pipeline via Inngest:

      1. handle-file → 2. parse-pdf → 3. chunk-text
      → 4. generate-embeddings → 5. write-vector-store

    Returns immediately; track progress at http://localhost:8288.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Encode bytes as base64 so they travel safely in the JSON event payload
    pdf_b64 = base64.b64encode(pdf_bytes).decode()

    logger.info(
        "Received PDF | filename=%s | namespace=%s | size=%d bytes",
        file.filename,
        namespace,
        len(pdf_bytes),
    )

    events = await inngest_client.send(
        inngest.Event(
            name="pdf/uploaded",
            data={
                "filename": file.filename,
                "namespace": namespace,
                "size_bytes": len(pdf_bytes),
                "pdf_b64": pdf_b64,
            },
        )
    )

    event_id = events[0].id if events else None

    # return {
    #     "status": "accepted",
    #     "message": (
    #         f"PDF '{file.filename}' queued for ingestion into namespace '{namespace}'. "
    #         "Watch step-by-step progress at http://localhost:8288."
    #     ),
    #     "event_id": events[0].id if events else None,
    #     "namespace": namespace,
    #     "filename": file.filename,
    #     "size_bytes": len(pdf_bytes),
    # }

    result = await wait_for_result(event_id, timeout=120.0)  # PDFs take longer
    if result is None:
        raise HTTPException(
            status_code=504,
            detail=f"Ingestion did not complete within 120 s. "
                   f"Check http://localhost:8288 for run {event_id}.",
        )
    return result


# ── RAG: Query ────────────────────────────────────────────────────────────────

@app.post("/query")
async def query_rag(body: QueryRequest):
    """
    Ask a question against ingested documents.

    Triggers the 5-step query pipeline:

      1. preprocess-query → 2. retrieve-chunks → 3. build-context
      → 4. generate-answer → 5. format-response

    Polls the Inngest run result (up to 60 s) and returns the final answer
    synchronously so callers don't need to poll separately.
    """
    logger.info(
        "Query received | namespace=%s | query=%s", body.namespace, body.query[:120]
    )

    events = await inngest_client.send(
        inngest.Event(
            name="query/requested",
            data={
                "query": body.query,
                "namespace": body.namespace,
                "top_k": body.top_k,
            },
        )
    )

    event_id = events[0].id if events else None

    # return {
    #     "status": "accepted",
    #     "message": (
    #         "Query pipeline triggered. The answer will appear in the Inngest Dev Server "
    #         "at http://localhost:8288. For synchronous results, poll /query/result/{event_id}."
    #     ),
    #     "event_id": event_id,
    #     "namespace": body.namespace,
    #     "query": body.query,
    # }

    result = await wait_for_result(event_id, timeout=60.0)
    if result is None:
        raise HTTPException(
            status_code=504,
            detail="Query pipeline did not complete within 60 s. "
                   f"Check http://localhost:8288 for run {event_id}.",
        )
    return result


# ── Namespace inspection ──────────────────────────────────────────────────────

@app.get("/namespaces/{namespace}")
async def inspect_namespace(namespace: str):
    """
    Return basic stats for a pgvector namespace.
    Useful for verifying that a PDF was ingested successfully.
    """
    try:
        from tools.vector_store_writer import VectorStore
        store = VectorStore(namespace=namespace)
        try:
            count = store.count()
        finally:
            store.close()
        return {
            "namespace": namespace,
            "chunk_count": count,
            "table": "documents",
            "status": "ready" if count > 0 else "empty",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Startup log ───────────────────────────────────────────────────────────────

@app.on_event("startup")
async def on_startup():
    logger.info("=" * 60)
    logger.info("RAG Demo API running")
    logger.info("  API docs  → http://localhost:8000/docs")
    logger.info("  Inngest   → http://localhost:8288")
    logger.info("=" * 60)
