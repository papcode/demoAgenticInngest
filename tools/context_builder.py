"""
tools/context_builder.py — Query Tool 3: Context Builder

Responsibility:
    Format the retrieved chunks into a structured prompt context string that
    the LLM Generator (Tool 4) can include in its prompt verbatim.

Independently testable:
    result = build_context(hits, clean_query="What is RAG?")
"""

import logging

logger = logging.getLogger(__name__)

# Maximum total characters in the assembled context.
# Keeps the final prompt within a safe token budget (~8 k tokens ≈ 32 k chars).
_MAX_CONTEXT_CHARS = 12_000


# ── Public API ────────────────────────────────────────────────────────────────

def build_context(
    hits: list[dict],
    *,
    clean_query: str = "",
    max_chars: int = _MAX_CONTEXT_CHARS,
) -> dict:
    """
    Convert retrieval hits into a formatted context block for the LLM.

    Args:
        hits:        List of hit dicts from Tool 2 (Retriever).
                     Each hit: {chunk_id, text, distance, metadata}.
        clean_query: The preprocessed user query (used for logging only).
        max_chars:   Soft cap on total context characters — excess chunks are
                     dropped (closest chunks are kept first).

    Returns:
        {
            "clean_query":     str,
            "context_string":  str  — the formatted block to inject into the prompt,
            "source_count":    int  — number of chunks included,
            "sources":         list[dict]  — summary of included sources,
        }
    """
    logger.info(
        "[ContextBuilder] Starting | n_hits=%d | query=%s",
        len(hits),
        clean_query[:120],
    )

    if not hits:
        raise ValueError(
            "ContextBuilder: no retrieval hits — cannot build context. "
            "Make sure documents have been ingested into this namespace."
        )

    # Hits are already ordered by ascending cosine distance from pgvector.
    # Build context blocks until we hit the char budget.
    blocks: list[str] = []
    sources: list[dict] = []
    total_chars = 0

    for i, hit in enumerate(hits):
        text = hit["text"].strip()
        meta = hit.get("metadata", {})
        source_label = meta.get("filename") or meta.get("file_id") or "unknown"
        chunk_label = f"[Source {i + 1} — {source_label}, chunk {meta.get('chunk_index', '?')}]"

        block = f"{chunk_label}\n{text}"

        if total_chars + len(block) > max_chars:
            logger.debug("[ContextBuilder] Budget reached at hit %d — stopping", i)
            break

        blocks.append(block)
        total_chars += len(block)
        sources.append(
            {
                "chunk_id": hit["chunk_id"],
                "filename": source_label,
                "chunk_index": meta.get("chunk_index"),
                "distance": hit["distance"],
            }
        )

    context_string = "\n\n---\n\n".join(blocks)

    logger.info(
        "[ContextBuilder] Done | included=%d chunks | total_chars=%d",
        len(blocks),
        total_chars,
    )

    return {
        "clean_query": clean_query,
        "context_string": context_string,
        "source_count": len(blocks),
        "sources": sources,
    }
