"""
main.py – FastAPI + Inngest entry point
----------------------------------------
Exposes:
  POST /research   → sends an Inngest event to kick off the pipeline
  GET  /health     → simple liveness check
  /api/inngest     → Inngest webhook endpoint (auto-registered by the SDK)
"""

import logging
import os

import inngest
import inngest.fast_api
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from inngest_functions.research_pipeline import register

# ── Config ──────────────────────────────────────────────────────────────────
load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger("app")

# ── Inngest client ──────────────────────────────────────────────────────────
inngest_client = inngest.Inngest(
    app_id="agentic-demo",
    logger=logging.getLogger("inngest"),
)

# Register all Inngest functions
research_pipeline_fn = register(inngest_client)

# ── FastAPI app ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Agentic Demo",
    description="Event-driven multi-agent pipeline using FastAPI + Inngest + Mistral",
    version="0.1.0",
)

# Mount the Inngest webhook handler at /api/inngest
inngest.fast_api.serve(app, inngest_client, [research_pipeline_fn])


# ── Request / Response schemas ───────────────────────────────────────────────
class ResearchRequest(BaseModel):
    query: str


class ResearchResponse(BaseModel):
    status: str
    message: str
    event_id: str | None = None


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/research", response_model=ResearchResponse)
async def trigger_research(body: ResearchRequest):
    """
    Send an Inngest event that triggers the multi-agent research pipeline.
    The pipeline runs asynchronously; use the Inngest Dev Server UI to
    inspect the run and retrieve the result.
    """
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    logger.info("Received research request: %s", body.query)

    ids = await inngest_client.send(
        inngest.Event(
            name="agent/research.requested",
            data={"query": body.query},
        )
    )

    event_id = ids[0] if ids else None
    logger.info("Inngest event dispatched, id=%s", event_id)

    return ResearchResponse(
        status="accepted",
        message=(
            "Pipeline triggered. Open the Inngest Dev Server at "
            "http://localhost:8288 to follow the run."
        ),
        event_id=event_id,
    )


# ── Dev runner ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
