"""
inngest_functions/ingestion_pipeline.py — RAG PDF Ingestion Workflow

Event:  pdf/uploaded
Payload:
    {
        "file_id":   str,   # content hash set by FastAPI before sending event
        "file_path": str,   # absolute path where the PDF was saved
        "filename":  str,
        "namespace": str,
        "size_bytes": int,
    }

Steps (each is a durable Inngest step — independently retried on failure):
  1. handle-file        → Validate + persist file metadata        [Tool 1]
  2. parse-pdf          → Extract text via pymupdf4llm            [Tool 2]
  3. chunk-text         → Split into overlapping chunks           [Tool 3]
  4. generate-embeddings→ Embed chunks (batched)                  [Tool 4]
  5. write-vector-store → Upsert into pgvector (PostgreSQL)                    [Tool 5]

Observability:
  All step inputs / outputs are visible in the Inngest Dev Server dashboard at
  http://localhost:8288.  Each step is individually retried on failure —
  a network timeout on the embedding API call does NOT re-parse the PDF.
"""
from result_store import set_result


import base64
import logging
from pathlib import Path

import inngest

from tools.file_handler import handle_file
from tools.pdf_parser import parse_pdf
from tools.text_chunker import chunk_text
from tools.embedding_generator import generate_embeddings
from tools.vector_store_writer import write_to_vector_store

logger = logging.getLogger(__name__)

ingestion_pipeline_fn: inngest.Function | None = None


def register(client: inngest.Inngest) -> inngest.Function:
    global ingestion_pipeline_fn

    @client.create_function(
        fn_id="pdf-ingestion-pipeline",
        trigger=inngest.TriggerEvent(event="pdf/uploaded"),
        retries=3,
    )
    async def ingestion_pipeline(ctx: inngest.Context, step: inngest.Step) -> dict:
        data = ctx.event.data
        event_id = ctx.event.id        # ← add this line


        # The FastAPI endpoint encodes the raw PDF bytes as base64 so they can
        # travel through the Inngest event payload (JSON).
        pdf_b64: str = data["pdf_b64"]
        original_filename: str = data["filename"]
        namespace: str = data.get("namespace", "default")

        pdf_bytes = base64.b64decode(pdf_b64)

        # ── Step 1: Handle file ───────────────────────────────────────────────
        file_meta: dict = await step.run(
            "handle-file",
            lambda: handle_file(pdf_bytes, original_filename, namespace=namespace),
        )
        logger.info("Step 1 done | file_id=%s", file_meta["file_id"])

        # ── Step 2: Parse PDF ─────────────────────────────────────────────────
        parsed: dict = await step.run(
            "parse-pdf",
            lambda: parse_pdf(
                file_meta["file_path"],
                file_id=file_meta["file_id"],
            ),
        )
        logger.info(
            "Step 2 done | pages=%d | chars=%d",
            parsed["page_count"],
            parsed["char_count"],
        )

        # ── Step 3: Chunk text ────────────────────────────────────────────────
        chunked: dict = await step.run(
            "chunk-text",
            lambda: chunk_text(
                parsed["full_text"],
                file_id=file_meta["file_id"],
                namespace=namespace,
                filename=file_meta["filename"],
            ),
        )
        logger.info("Step 3 done | chunks=%d", chunked["chunk_count"])

        # ── Step 4: Generate embeddings ───────────────────────────────────────
        # Embeds all chunks in batches — if the API call times out, only this
        # step is retried; the PDF is NOT re-parsed.
        embedded: dict = await step.run(
            "generate-embeddings",
            lambda: generate_embeddings(
                chunked["chunks"],
                file_id=file_meta["file_id"],
                namespace=namespace,
            ),
        )
        logger.info(
            "Step 4 done | embedded=%d | dim=%d",
            embedded["chunk_count"],
            embedded["embedding_dim"],
        )

        # ── Step 5: Write to vector store ─────────────────────────────────────
        stored: dict = await step.run(
            "write-vector-store",
            lambda: write_to_vector_store(
                embedded["embedded_chunks"],
                file_id=file_meta["file_id"],
                namespace=namespace,
            ),
        )
        logger.info("Step 5 done | stored=%d chunks", stored["chunks_stored"])

        # ← NEW
        set_result(event_id, {
            "status": "complete",
            "namespace": namespace,
            "filename": file_meta["filename"],
            "chunks_written": chunked["chunk_count"]
        })

        # Final summary returned to the Inngest Dev Server
        return {
            "file_id": file_meta["file_id"],
            "filename": file_meta["filename"],
            "namespace": namespace,
            "page_count": parsed["page_count"],
            "chunk_count": chunked["chunk_count"],
            "chunks_stored": stored["chunks_stored"],
            "embedding_dim": embedded["embedding_dim"],
            #"collection": stored["collection"],
        }

    ingestion_pipeline_fn = ingestion_pipeline
    return ingestion_pipeline
