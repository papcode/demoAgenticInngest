"""
Agent 2 – Researcher
--------------------
Receives a single sub-task string and generates a concise answer
or a short information paragraph about it using the LLM.
"""

import logging
from agents.llm_client import call_llm

logger = logging.getLogger("researcher_agent")

SYSTEM_PROMPT = """You are a knowledgeable research assistant.
Given a specific sub-task or question, provide a concise, factual answer
in 2–4 sentences. Be direct and informative."""


def run(task: str) -> str:
    """Return a short research result for the given task."""
    logger.info("[Researcher] Working on task: %s", task)
    result = call_llm(SYSTEM_PROMPT, task)
    logger.info("[Researcher] Completed task.")
    return result
