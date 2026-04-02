"""
agents/llm_client.py — Thin Mistral wrapper (chat + embeddings).

Both the original research pipeline and the new RAG pipeline import from here,
so there is a single place to swap the underlying model provider.
"""

import logging
from mistralai import Mistral
import config

logger = logging.getLogger(__name__)

_client: Mistral | None = None


def _get_client() -> Mistral:
    global _client
    if _client is None:
        _client = Mistral(api_key=config.MISTRAL_API_KEY)
    return _client


# ── Chat ──────────────────────────────────────────────────────────────────────

def chat(system: str, user: str, *, model: str | None = None) -> str:
    """
    Single-turn chat completion.

    Args:
        system: System prompt.
        user:   User message.
        model:  Override the default chat model from config.

    Returns:
        The assistant's reply as a plain string.
    """
    model = model or config.MISTRAL_CHAT_MODEL
    logger.debug("chat | model=%s | user=%s…", model, user[:80])

    response = _get_client().chat.complete(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    reply = response.choices[0].message.content
    logger.debug("chat | reply=%s…", str(reply)[:120])
    return reply


# ── Embeddings ────────────────────────────────────────────────────────────────

def embed(texts: list[str], *, model: str | None = None) -> list[list[float]]:
    """
    Generate embeddings for a batch of texts.

    Args:
        texts: Non-empty list of strings to embed.
        model: Override the default embedding model from config.

    Returns:
        List of float vectors, one per input text.
    """
    if not texts:
        raise ValueError("embed() called with an empty list")

    model = model or config.MISTRAL_EMBED_MODEL
    logger.debug("embed | model=%s | n_texts=%d", model, len(texts))

    response = _get_client().embeddings.create(model=model, inputs=texts)
    vectors = [item.embedding for item in response.data]
    logger.debug("embed | dim=%d", len(vectors[0]) if vectors else 0)
    return vectors


def embed_one(text: str, *, model: str | None = None) -> list[float]:
    """Convenience wrapper — embed a single string."""
    return embed([text], model=model)[0]
