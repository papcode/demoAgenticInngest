"""
Inngest Workflow – research_pipeline
-------------------------------------
Orchestrates the three agents as durable, retryable Inngest steps:

  Step 1 (plan)      → Planner agent: decompose the query
  Step 2-N (research) → Researcher agent: one step per sub-task
  Step N+1 (summarize)→ Summarizer agent: merge findings into final answer

Each step is independently retried by Inngest on failure, and the full
run is visible in the Inngest Dev Server dashboard.
"""

import logging
from typing import Any

import inngest
from agents import planner, researcher, summarizer

logger = logging.getLogger("inngest_workflow")


def register(inngest_client: inngest.Inngest) -> inngest.Function:

    @inngest_client.create_function(
        fn_id="research_pipeline",
        trigger=inngest.TriggerEvent(event="agent/research.requested"),
    )
    async def research_pipeline(ctx: inngest.Context) -> dict[str, Any]:
        query: str = ctx.event.data.get("query", "")
        if not query:
            raise ValueError("Event data must contain a non-empty 'query' field.")

        ctx.logger.info("=== Pipeline started | query: %s ===", query)

        # ── Step 1: Plan ────────────────────────────────────────────────────
        sub_tasks: list[str] = await ctx.step.run(
            "plan-query",
            lambda: planner.run(query),
        )
        ctx.logger.info("Plan produced %d sub-tasks: %s", len(sub_tasks), sub_tasks)

        # ── Steps 2-N: Research each sub-task ───────────────────────────────
        findings: list[str] = []
        for i, task in enumerate(sub_tasks):
            # Each sub-task is its own durable step – individually retryable.
            finding: str = await ctx.step.run(
                f"research-task-{i + 1}",
                lambda t=task: researcher.run(t),
            )
            findings.append(finding)
            ctx.logger.info("Finding %d/%d collected.", i + 1, len(sub_tasks))

        # ── Final step: Summarize ────────────────────────────────────────────
        final_answer: str = await ctx.step.run(
            "summarize-findings",
            lambda: summarizer.run(query, findings),
        )
        ctx.logger.info("=== Pipeline complete ===")

        return {
            "query": query,
            "sub_tasks": sub_tasks,
            "findings": findings,
            "final_answer": final_answer,
        }

    return research_pipeline