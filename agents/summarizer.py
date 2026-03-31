"""
Agent 3 – Summarizer
---------------------
Receives the original query plus all research findings and produces
a clean, coherent final answer for the user.
"""

import logging
from agents.llm_client import call_llm

logger = logging.getLogger("summarizer_agent")

SYSTEM_PROMPT = """You are a summarization assistant.
You will receive a user's original question followed by several research
findings gathered by a research agent. Synthesize the findings into a
single, well-structured answer that directly addresses the user's question.
Use plain language. Avoid repeating the sub-task headings."""


def run(query: str, findings: list[str]) -> str:
    """Synthesize all research findings into a final answer."""
    logger.info("[Summarizer] Synthesizing %d findings.", len(findings))

    findings_block = "\n\n".join(
        f"Finding {i + 1}:\n{text}" for i, text in enumerate(findings)
    )
    user_message = f"Original question: {query}\n\n{findings_block}"

    summary = call_llm(SYSTEM_PROMPT, user_message)
    logger.info("[Summarizer] Summary ready.")
    return summary
