"""
agents/researcher.py — Answers a single research sub-task concisely.
"""

import logging
from agents.llm_client import chat

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are a diligent researcher. Answer the given research sub-task concisely
but thoroughly, using factual information. Keep your answer to 2-4 paragraphs.
""".strip()


def research(sub_task: str) -> str:
    logger.info("Researcher | sub_task=%s", sub_task[:120])
    answer = chat(SYSTEM_PROMPT, sub_task)
    logger.info("Researcher | answer_len=%d", len(answer))
    return answer
