"""
agents/summarizer.py — Synthesises multiple research findings into a final answer.
"""

import logging
from agents.llm_client import chat

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are an expert writer. Synthesise the provided research findings into a
single, coherent, well-structured answer. Eliminate redundancy, maintain
accuracy, and write in a clear, authoritative voice.
""".strip()


def summarize(query: str, findings: list[str]) -> str:
    logger.info("Summarizer | n_findings=%d", len(findings))

    findings_text = "\n\n".join(
        f"Finding {i + 1}:\n{f}" for i, f in enumerate(findings)
    )
    user_msg = f"Original question: {query}\n\nResearch findings:\n{findings_text}"

    summary = chat(SYSTEM_PROMPT, user_msg)
    logger.info("Summarizer | summary_len=%d", len(summary))
    return summary
