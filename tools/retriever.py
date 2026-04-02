"""
tools/retriever.py — Query Tool 2: Retriever

Responsibility:
    Embed the clean query and fetch the top-k most relevant chunks from the
    vector store for the given namespace.

Independently testable:
    result = retrieve("What is RAG?", namespace="my-docs")
"""

import logging

import config
from agents.llm_client import embed_one
from tools.vector_store_writer import VectorStore

logger = logging.getLogger(__name__)


# ── Public API ────────────────────────────────────────────────────────────────

def retrieve(
    clean_query: str,
    *,
    namespace: str = "default",
    top_k: int | None = None,
    where: dict | None = None,
) -> dict:
    """
    Embed ``clean_query`` and return the top-k matching chunks.

    Args:
        clean_query: Preprocessed user query (output of Tool 1).
        namespace:   Vector store collection to search.
        top_k:       Number of results to retrieve (defaults to config.TOP_K).
        where:       Optional ChromaDB metadata filter (e.g. ``{"file_id": "abc"}``).

    Returns:
        {
            "clean_query":   str,
            "namespace":     str,
            "top_k":         int,
            "hits":          list[dict]  — each: {chunk_id, text, distance, metadata}
        }
    """
    k = top_k or config.TOP_K
    logger.info(
        "[Retriever] Starting | namespace=%s | top_k=%d | query=%s",
        namespace,
        k,
        clean_query[:120],
    )

    # Embed the query
    query_vector = embed_one(clean_query)
    logger.debug("[Retriever] Query embedded | dim=%d", len(query_vector))

    # Fetch from vector store
    store = VectorStore(namespace=namespace)
    hits = store.query(query_vector, top_k=k, where=where)

    logger.info(
        "[Retriever] Done | namespace=%s | hits=%d", namespace, len(hits)
    )

    return {
        "clean_query": clean_query,
        "namespace": namespace,
        "top_k": k,
        "hits": hits,
    }
