"""
inngest_functions/query_pipeline.py — RAG Query Workflow

Event:  query/requested
Payload:
    {
        "query":     str,
        "namespace": str,   # which document collection to search
        "top_k":     int | None,
    }

Steps (each is a durable Inngest step):
  1. preprocess-query   → Normalise / clean the query             [Tool 1]
  2. retrieve-chunks    → Embed query + vector search             [Tool 2]
  3. build-context      → Format hits into an LLM prompt block    [Tool 3]
  4. generate-answer    → Call Mistral with context + query       [Tool 4]
  5. format-response    → Assemble the final API payload          [Tool 5]

The completed result is stored by Inngest and returned to the FastAPI
endpoint via event-result polling (see main.py).
"""
from result_store import set_result

import logging

import inngest

from tools.query_preprocessor import preprocess_query
from tools.retriever import retrieve
from tools.context_builder import build_context
from tools.llm_generator import generate_answer
from tools.response_formatter import format_response

logger = logging.getLogger(__name__)

query_pipeline_fn: inngest.Function | None = None


def register(client: inngest.Inngest) -> inngest.Function:
    global query_pipeline_fn

    @client.create_function(
        fn_id="rag-query-pipeline",
        trigger=inngest.TriggerEvent(event="query/requested"),
        retries=2,
    )
    async def query_pipeline(ctx: inngest.Context, step: inngest.Step) -> dict:
        data = ctx.event.data

        #ADDED 03/04/2026
        event_id = ctx.event.id        # ← add this line

        raw_query: str = data["query"]
        namespace: str = data.get("namespace", "default")
        top_k: int | None = data.get("top_k")

        # ── Step 1: Preprocess query ──────────────────────────────────────────
        preprocessed: dict = await step.run(
            "preprocess-query",
            lambda: preprocess_query(raw_query),
        )
        clean_query = preprocessed["clean_query"]
        logger.info("Step 1 done | clean_query=%s", clean_query[:120])

        # ── Step 2: Retrieve chunks ───────────────────────────────────────────
        retrieval: dict = await step.run(
            "retrieve-chunks",
            lambda: retrieve(clean_query, namespace=namespace, top_k=top_k),
        )
        logger.info("Step 2 done | hits=%d", len(retrieval["hits"]))

        # ── Step 3: Build context ─────────────────────────────────────────────
        context: dict = await step.run(
            "build-context",
            lambda: build_context(retrieval["hits"], clean_query=clean_query),
        )
        logger.info(
            "Step 3 done | source_count=%d | context_chars=%d",
            context["source_count"],
            len(context["context_string"]),
        )

        # ── Step 4: Generate answer ───────────────────────────────────────────
        generated: dict = await step.run(
            "generate-answer",
            lambda: generate_answer(
                context["context_string"],
                clean_query=clean_query,
                original_query=raw_query,
            ),
        )
        logger.info("Step 4 done | answer_len=%d", len(generated["raw_answer"]))

        # ── Step 5: Format response ───────────────────────────────────────────
        final: dict = await step.run(
            "format-response",
            lambda: format_response(
                generated["raw_answer"],
                original_query=raw_query,
                clean_query=clean_query,
                sources=context["sources"],
                namespace=namespace,
            ),
        )
        logger.info("Step 5 done | sources_used=%d", final["sources_used"])

        # ← NEW: publish result so FastAPI can pick it up
        set_result(event_id, final)
    
        return final

    query_pipeline_fn = query_pipeline
    return query_pipeline
