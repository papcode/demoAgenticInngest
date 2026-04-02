"""
tools/text_chunker.py — Tool 3: Text Chunker

Responsibility:
    Split a large block of text into overlapping chunks suitable for embedding
    and vector storage.  Uses a simple sliding-window strategy that respects
    sentence / paragraph boundaries where possible.

Independently testable:
    chunks = chunk_text("Long document text...", file_id="abc", namespace="ns")
"""

import logging
import re

import config

logger = logging.getLogger(__name__)


# ── Public API ────────────────────────────────────────────────────────────────

def chunk_text(
    full_text: str,
    *,
    file_id: str = "",
    namespace: str = "default",
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    filename: str = "",
) -> dict:
    """
    Split ``full_text`` into overlapping chunks.

    Args:
        full_text:     The complete document text (Markdown or plain text).
        file_id:       Correlation ID propagated from Tool 1.
        namespace:     Vector store collection / namespace name.
        chunk_size:    Max characters per chunk (defaults to config.CHUNK_SIZE).
        chunk_overlap: Overlap in characters between adjacent chunks
                       (defaults to config.CHUNK_OVERLAP).
        filename:      Original filename used to populate chunk metadata.

    Returns:
        {
            "file_id":    str,
            "namespace":  str,
            "chunks":     list[dict]  — each dict has keys:
                              "chunk_id"  : str  e.g. "abc123_0"
                              "text"      : str
                              "char_count": int
                              "index"     : int  (0-based position in document)
                              "metadata"  : dict (file_id, filename, namespace, index)
            "chunk_count": int,
        }
    """
    size = chunk_size or config.CHUNK_SIZE
    overlap = chunk_overlap or config.CHUNK_OVERLAP

    logger.info(
        "[TextChunker] Starting | file_id=%s | text_len=%d | chunk_size=%d | overlap=%d",
        file_id,
        len(full_text),
        size,
        overlap,
    )

    if not full_text.strip():
        raise ValueError("TextChunker: received empty text")
    if overlap >= size:
        raise ValueError(
            f"TextChunker: chunk_overlap ({overlap}) must be < chunk_size ({size})"
        )

    raw_chunks = _sliding_window(full_text, size, overlap)

    chunks = []
    for idx, text in enumerate(raw_chunks):
        chunk_id = f"{file_id}_{idx}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "char_count": len(text),
                "index": idx,
                "metadata": {
                    "file_id": file_id,
                    "filename": filename,
                    "namespace": namespace,
                    "chunk_index": idx,
                },
            }
        )

    logger.info(
        "[TextChunker] Done | file_id=%s | produced %d chunks", file_id, len(chunks)
    )

    return {
        "file_id": file_id,
        "namespace": namespace,
        "chunks": chunks,
        "chunk_count": len(chunks),
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sliding_window(text: str, size: int, overlap: int) -> list[str]:
    """
    Produce overlapping windows over ``text``.

    The algorithm advances by (size - overlap) characters each step, but
    snaps each boundary to the nearest sentence-ending punctuation so chunks
    don't cut mid-sentence when possible.
    """
    step = size - overlap
    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + size, text_len)

        # If we're not at the very end, try to snap to a sentence boundary
        if end < text_len:
            snap = _find_sentence_end(text, end, window=120)
            if snap:
                end = snap

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = end - overlap

    return chunks


# Sentence-ending punctuation followed by whitespace or end-of-string
_SENTENCE_END = re.compile(r"[.!?…]\s")


def _find_sentence_end(text: str, near: int, window: int = 120) -> int | None:
    """
    Search backwards from ``near`` for a sentence-end within ``window`` chars.
    Returns the position *after* the sentence-end character, or None.
    """
    search_start = max(0, near - window)
    segment = text[search_start:near]
    matches = list(_SENTENCE_END.finditer(segment))
    if matches:
        last = matches[-1]
        return search_start + last.end()
    return None
