# Agentic Demo — FastAPI + Inngest + Mistral

A minimal but fully functional **multi-agent pipeline** demo.
A single HTTP request triggers an event-driven workflow where three
specialised agents collaborate to research and answer a user query.

---

## Architecture Overview

```
POST /research
      │
      ▼
 FastAPI app  ──send event──▶  Inngest Dev Server
                                       │
                          ┌────────────▼────────────┐
                          │   research_pipeline fn   │
                          │                          │
                          │  Step 1: plan-query      │──▶ Planner Agent
                          │                          │      (LLM: decompose)
                          │  Step 2: research-task-1 │──▶ Researcher Agent
                          │  Step 3: research-task-2 │──▶ Researcher Agent
                          │  Step N: research-task-N │──▶ Researcher Agent
                          │                          │
                          │  Step N+1: summarize     │──▶ Summarizer Agent
                          └──────────────────────────┘     (LLM: synthesize)
```

Inngest acts as the **orchestration backbone**: it receives the event, invokes
each step in order, retries individual steps on failure, and provides full
observability through its Dev Server UI.

---

## Agents

| Agent | File | Responsibility |
|---|---|---|
| **Planner** | `agents/planner.py` | Breaks the user query into 2–4 focused research sub-tasks |
| **Researcher** | `agents/researcher.py` | Answers one sub-task concisely (called once per sub-task) |
| **Summarizer** | `agents/summarizer.py` | Synthesises all findings into a final, coherent answer |

All agents share a single `agents/llm_client.py` that wraps the Mistral API.

---

## Project Structure

```
agent-demo/
├── main.py                          # FastAPI app + Inngest setup
├── requirements.txt
├── .env.example
├── agents/
│   ├── __init__.py
│   ├── llm_client.py                # Shared Mistral wrapper
│   ├── planner.py                   # Agent 1
│   ├── researcher.py                # Agent 2
│   └── summarizer.py                # Agent 3
└── inngest_functions/
    ├── __init__.py
    └── research_pipeline.py         # Inngest workflow definition
```

---

## Setup

### 1. Prerequisites

- Python 3.10+
- A [Mistral API key](https://console.mistral.ai/)
- [Inngest Dev Server](https://www.inngest.com/docs/local-development)

### 2. Install dependencies

```bash
cd agent-demo
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env and set your MISTRAL_API_KEY
```

### 4. Start the Inngest Dev Server

```bash
# Install the Inngest CLI (once)
npx inngest-cli@latest dev

# Or via npm globally
npm install -g inngest-cli
inngest dev
```

The Dev Server starts at **http://localhost:8288** and acts as a local
event broker + observability dashboard.

### 5. Start the FastAPI app

```bash
INNGEST_DEV=1 uvicorn main:app --reload
```

The app starts at **http://localhost:8000**.
On startup it auto-syncs your functions with the Inngest Dev Server.

---

## Usage

### Trigger a pipeline run

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main differences between transformer and RNN architectures in deep learning?"}'
```

Response:
```json
{
  "status": "accepted",
  "message": "Pipeline triggered. Open the Inngest Dev Server at http://localhost:8288 to follow the run.",
  "event_id": "01J..."
}
```

### Watch the run

Open **http://localhost:8288** → click the run to see each step execute in
real time, with logs, timing, and output of every agent call.

### Check API docs

FastAPI's auto-generated docs are at **http://localhost:8000/docs**.

---

## How the Orchestration Works

1. `POST /research` sends an `agent/research.requested` Inngest event containing the query.
2. Inngest routes the event to the `research_pipeline` function.
3. Inside the function, each `step.run(...)` call is a **durable step**:
   - Steps execute sequentially.
   - If a step fails (e.g. network timeout to Mistral), Inngest retries
     **only that step**, not the whole pipeline.
   - Completed step results are stored so they are never re-executed on retry.
4. The final step returns a dict with `sub_tasks`, `findings`, and `final_answer`,
   visible in the Dev Server dashboard.

---

## Example Queries to Try

- `"Explain the pros and cons of microservices vs monolithic architecture"`
- `"What are the key factors affecting climate change?"`
- `"How does HTTPS work, and why is it secure?"`
- `"What makes a good product roadmap?"`
