"""
Agent 1 – Planner
-----------------
Receives a raw user query and breaks it down into a numbered list
of concrete sub-tasks that the Researcher agent should tackle.
"""

import logging
from agents.llm_client import call_llm

logger = logging.getLogger("planner_agent")

SYSTEM_PROMPT = """You are a planning assistant.
Given a user's question or topic, decompose it into 2–4 clear,
focused research sub-tasks. Return ONLY a numbered list, one task per line.
Do not add explanations or preamble."""


def run(query: str) -> list[str]:
    """Return a list of sub-tasks for the given query."""
    logger.info("[Planner] Breaking down query: %s", query)
    raw = call_llm(SYSTEM_PROMPT, query)
    tasks = [line.strip() for line in raw.splitlines() if line.strip()]
    logger.info("[Planner] Generated %d sub-tasks", len(tasks))
    return tasks
