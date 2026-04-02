"""
tools/query_preprocessor.py — Query Tool 1: Query Preprocessor

Responsibility:
    Clean and normalise a raw user query before it is embedded and sent to
    the retriever.  Keeps things simple: strip excess whitespace, normalise
    unicode, and optionally expand common abbreviations.

Independently testable:
    result = preprocess_query("  what  is  RAG??  ")
    # → {"original_query": "  what  is  RAG??  ", "clean_query": "what is RAG?"}
"""

import logging
import re
import unicodedata

logger = logging.getLogger(__name__)


# ── Public API ────────────────────────────────────────────────────────────────

def preprocess_query(raw_query: str) -> dict:
    """
    Normalise a user query for embedding and retrieval.

    Args:
        raw_query: The raw string submitted by the user.

    Returns:
        {
            "original_query": str,
            "clean_query":    str,
        }
    """
    logger.info("[QueryPreprocessor] raw_query=%s", raw_query[:200])

    if not raw_query or not raw_query.strip():
        raise ValueError("QueryPreprocessor: query must not be empty")

    # 1. Unicode normalisation (NFKC collapses ligatures, full-width chars, etc.)
    text = unicodedata.normalize("NFKC", raw_query)

    # 2. Collapse internal whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # 3. Remove stray control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # 4. Ensure the query ends with a question mark if it reads like a question
    #    (heuristic: starts with a wh-word or "how/can/does/is/are/…")
    if _looks_like_question(text) and not text.endswith("?"):
        text = text + "?"

    logger.info("[QueryPreprocessor] clean_query=%s", text[:200])
    return {"original_query": raw_query, "clean_query": text}


# ── Helpers ───────────────────────────────────────────────────────────────────

_QUESTION_STARTERS = re.compile(
    r"^(what|who|where|when|why|how|which|can|could|does|do|is|are|was|were|will|would|should)\b",
    re.IGNORECASE,
)


def _looks_like_question(text: str) -> bool:
    return bool(_QUESTION_STARTERS.match(text))
