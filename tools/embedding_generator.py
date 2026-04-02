"""
tools/embedding_generator.py — Tool 4: Embedding Generator

Responsibility:
    Generate vector embeddings for a list of text chunks using the configured
    embedding model (Mistral by default).  Supports batching to stay within
    API request-size limits, and attaches the embedding back to each chunk dict.

Independently testable:
    result = generate_embeddings(chunks, file_id="abc", namespace="ns")
"""

import logging

from agents.llm_client import embed

logger = logging.getLogger(__name__)

# Mistral's embedding endpoint accepts up to 512 KB of text per request.
# A conservative batch of 32 chunks keeps us well within that limit.
_DEFAULT_BATCH_SIZE = 32


# ── Public API ────────────────────────────────────────────────────────────────

def generate_embeddings(
    chunks: list[dict],
    *,
    file_id: str = "",
    namespace: str = "default",
    batch_size: int = _DEFAULT_BATCH_SIZE,
) -> dict:
    """
    Embed each chunk's ``text`` field and attach the vector as ``embedding``.

    Args:
        chunks:     List of chunk dicts produced by Tool 3 (TextChunker).
                    Each dict must contain at least ``{"chunk_id": str, "text": str}``.
        file_id:    Correlation ID for logging.
        namespace:  Propagated to output for downstream tools.
        batch_size: Number of texts to embed per API call.

    Returns:
        {
            "file_id":       str,
            "namespace":     str,
            "embedded_chunks": list[dict]  — original chunk dicts + "embedding" key,
            "chunk_count":   int,
            "embedding_dim": int,
        }
    """
    logger.info(
        "[EmbeddingGenerator] Starting | file_id=%s | n_chunks=%d | batch_size=%d",
        file_id,
        len(chunks),
        batch_size,
    )

    if not chunks:
        raise ValueError("EmbeddingGenerator: received empty chunks list")

    embedded: list[dict] = []

    for batch_start in range(0, len(chunks), batch_size):
        batch = chunks[batch_start : batch_start + batch_size]
        texts = [c["text"] for c in batch]

        logger.debug(
            "[EmbeddingGenerator] Embedding batch %d-%d of %d",
            batch_start,
            batch_start + len(batch) - 1,
            len(chunks),
        )

        vectors = embed(texts)

        for chunk, vector in zip(batch, vectors):
            embedded.append({**chunk, "embedding": vector})

    dim = len(embedded[0]["embedding"]) if embedded else 0

    logger.info(
        "[EmbeddingGenerator] Done | file_id=%s | n_embedded=%d | dim=%d",
        file_id,
        len(embedded),
        dim,
    )

    return {
        "file_id": file_id,
        "namespace": namespace,
        "embedded_chunks": embedded,
        "chunk_count": len(embedded),
        "embedding_dim": dim,
    }
