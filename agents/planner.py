"""
agents/planner.py — Breaks a user query into 2-4 focused research sub-tasks.
"""

import json
import logging
from agents.llm_client import chat

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
You are a research planner. Given a user question, decompose it into 2-4
focused, independent sub-tasks that together will fully answer the question.

Return ONLY a valid JSON array of strings, e.g.:
["sub-task 1", "sub-task 2", "sub-task 3"]

No preamble, no markdown, just the JSON array.
""".strip()


def plan(query: str) -> list[str]:
    logger.info("Planner | query=%s", query[:120])
    raw = chat(SYSTEM_PROMPT, query)

    # Strip markdown fences if the model adds them
    cleaned = raw.strip().strip("```json").strip("```").strip()
    sub_tasks: list[str] = json.loads(cleaned)

    logger.info("Planner | produced %d sub-tasks", len(sub_tasks))
    return sub_tasks
