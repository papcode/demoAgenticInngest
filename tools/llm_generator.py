"""
tools/llm_generator.py — Query Tool 4: LLM Generator

Responsibility:
    Combine the context block and the user query into a RAG prompt, call the
    configured LLM, and return the raw generated answer.

Independently testable:
    result = generate_answer(context_string="...", clean_query="What is RAG?")
"""

import logging

from agents.llm_client import chat

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are a knowledgeable assistant that answers questions strictly based on
the provided document context.

Rules:
- Answer only using information present in the context.
- If the context does not contain enough information to answer the question,
  say "I could not find sufficient information in the provided documents."
- Be concise, precise, and helpful.
- Do not fabricate facts or cite sources not present in the context.
""".strip()

USER_TEMPLATE = """
Context:
{context}

Question:
{query}

Answer:
""".strip()


# ── Public API ────────────────────────────────────────────────────────────────

def generate_answer(
    context_string: str,
    *,
    clean_query: str,
    original_query: str = "",
) -> dict:
    """
    Run RAG completion.

    Args:
        context_string: Formatted context from Tool 3 (ContextBuilder).
        clean_query:    Preprocessed query from Tool 1.
        original_query: The raw user query (attached to output for reference).

    Returns:
        {
            "original_query": str,
            "clean_query":    str,
            "raw_answer":     str  — the LLM's reply,
        }
    """
    logger.info(
        "[LLMGenerator] Starting | query=%s | context_chars=%d",
        clean_query[:120],
        len(context_string),
    )

    user_msg = USER_TEMPLATE.format(context=context_string, query=clean_query)
    raw_answer = chat(SYSTEM_PROMPT, user_msg)

    logger.info(
        "[LLMGenerator] Done | answer_len=%d chars", len(raw_answer)
    )

    return {
        "original_query": original_query or clean_query,
        "clean_query": clean_query,
        "raw_answer": raw_answer,
    }
