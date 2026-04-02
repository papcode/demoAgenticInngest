"""
tools/response_formatter.py — Query Tool 5: Response Formatter

Responsibility:
    Take the raw LLM answer and all upstream metadata and assemble the final
    structured API response that the FastAPI query endpoint returns to the caller.

Independently testable:
    result = format_response(
        raw_answer="RAG stands for...",
        original_query="What is RAG?",
        clean_query="What is RAG?",
        sources=[{"chunk_id": "abc_0", "filename": "paper.pdf", ...}],
        namespace="my-docs",
    )
"""

import logging
import time

logger = logging.getLogger(__name__)


# ── Public API ────────────────────────────────────────────────────────────────

def format_response(
    raw_answer: str,
    *,
    original_query: str,
    clean_query: str,
    sources: list[dict],
    namespace: str,
) -> dict:
    """
    Assemble the final query response payload.

    Args:
        raw_answer:     The LLM-generated answer string (from Tool 4).
        original_query: The raw user query (from Tool 1).
        clean_query:    The preprocessed query (from Tool 1).
        sources:        Source chunk summaries (from Tool 3 / ContextBuilder).
        namespace:      Vector store namespace that was queried.

    Returns:
        A dict that is JSON-serialisable and suitable for returning directly
        from the FastAPI endpoint:
        {
            "answer":         str,
            "query":          str,
            "namespace":      str,
            "sources_used":   int,
            "sources":        list[dict],
            "answered_at":    float  — unix timestamp,
        }
    """
    logger.info(
        "[ResponseFormatter] Formatting final response | namespace=%s | sources=%d",
        namespace,
        len(sources),
    )

    answer = raw_answer.strip() if raw_answer else "(no answer generated)"

    # Build citation-friendly source list
    formatted_sources = []
    for s in sources:
        formatted_sources.append(
            {
                "filename": s.get("filename", "unknown"),
                "chunk_id": s.get("chunk_id", ""),
                "chunk_index": s.get("chunk_index"),
                "relevance_score": round(1 - float(s.get("distance", 1)), 4),
            }
        )

    result = {
        "answer": answer,
        "query": original_query,
        "namespace": namespace,
        "sources_used": len(formatted_sources),
        "sources": formatted_sources,
        "answered_at": time.time(),
    }

    logger.info(
        "[ResponseFormatter] Done | answer_len=%d | sources=%d",
        len(answer),
        len(formatted_sources),
    )
    return result
