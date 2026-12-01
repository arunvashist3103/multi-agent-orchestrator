# Multi-Agent Research & Writing Service

A production-ready, checkpointed **Multi-Agent Research & Writing Orchestrator** built with **FastAPI**, **LangGraph**, **PostgreSQL (`PostgresSaver`)**, **Groq**, and **Tavily**.

Designed for human-in-the-loop (HITL) enterprise workflows, the service decouples web-grounded fact gathering from executive prose synthesis, persists graph state across multi-turn human reviews (`approve`, `edit`, `reject`)—including across service restarts—and enforces deterministic guardrails, PII-redacted observability, and 2-hop automated evaluations.

---

## High-Level Architecture (HLD)

```mermaid
flowchart TD
    Client(["Client / API Consumer"])

    subgraph FastAPI["FastAPI Service Layer (main.py)"]
        MW["Middleware: X-Request-ID & Latency Logger"]
        EP1["POST /research"]
        EP2["POST /review/{thread_id}"]
        Probes["GET /health (Liveness) & GET /ready (Readiness)"]
        Err["Exception Mapper (400 / 404 / 429 / 502 / 503 / 504)"]
    end

    subgraph LangGraph["Checkpointed StateGraph (graph.py)"]
        Start((START)) --> Researcher["researcher Node\n(qwen/qwen3.8-27b + RetryPolicy)"]
        Researcher <--> Search["web_search Tool\n(Tavily, 400-char snippet cap)"]
        Researcher --> Review{"human_review Node\ninterrupt()"}
        Review -- "approve / edit" --> Writer["writer Node\n(openai/gpt-oss-120b + RetryPolicy)"]
        Review -- "reject (redo_count <= max_redos)" --> Researcher
        Writer --> End((END))
    end

    PG[("PostgreSQL 16\npsycopg_pool + PostgresSaver")]

    Client --> MW
    MW --> EP1 & EP2 & Probes
    EP1 -- "New thread_id" --> Start
    EP2 -- "Command(resume=decision)" --> Review
    LangGraph <--> PG
    Probes -- "SELECT 1" --> PG
    FastAPI -.-> Err
```

Research and writing execute synchronously during their respective HTTP requests; there is no background worker polling for approval. When human input is required, the graph pauses cleanly at `interrupt()`, persists its checkpoint to PostgreSQL, and returns a `pending_review` payload with a `thread_id`.

---

## Architecture Decision Records (ADRs)

### ADR-001: Heterogeneous Model Routing (`qwen3.8-27b` Researcher vs. `gpt-oss-120b` Writer)
* **Context:** Tool-calling research loops require multiple fast ReAct turns over noisy search snippets, whereas final executive synthesis requires high instruction adherence and prose fluency in a single pass.
* **Decision:** Route `research_node` to `qwen/qwen3.8-27b` (bounded with `recursion_limit=8` and a 2-search prompt budget) and `writer_node` to `openai/gpt-oss-120b` via `pydantic-settings`.
* **Consequence:** Prevents runaway search loops on unanswerable queries, cuts input-token usage by 43% within Groq's 7k ITPM ceiling, and preserves high-reasoning synthesis quality for the final deliverable.

### ADR-002: PostgreSQL Checkpointing Over In-Memory State
* **Context:** Human review cycles (`PendingReview` → `/review/{thread_id}`) span arbitrary wall-clock durations and must survive worker restarts or horizontal scaling.
* **Decision:** Persist LangGraph checkpoints in PostgreSQL 16 via `PostgresSaver` backed by a bounded `psycopg_pool.ConnectionPool` (`min_size=2`, `max_size=10`, `prepare_threshold=0`).
* **Consequence:** Enables stateless FastAPI replicas and crash-recoverable HITL workflows, with `/ready` probing `SELECT 1` for orchestrator health checks.

### ADR-003: Dual-Layer Retry Isolation (`RetryPolicy` vs. `max_redos`)
* **Context:** Transient upstream LLM timeouts and tool-call formatting errors are infrastructure failures, whereas human `reject` decisions represent semantic quality refinements.
* **Decision:** Handle transient provider errors (`BadRequestError`, `APITimeoutError`, `APIConnectionError`) transparently inside node-level `RetryPolicy(max_attempts=3)` (in addition to Groq SDK retries) without incrementing `redo_count`, reserving `MAX_REDOS=2` exclusively for human reviewer rejections.
* **Consequence:** Upstream flakiness never penalizes the user's editorial revision budget. At the `MAX_REDOS` limit, `POST /review/{thread_id}` refuses further rejections with HTTP `400`, while direct graph callers fall back to `writer` cleanly.

### ADR-004: State-Isolated Writer Input to Prevent Draft Leakage
* **Context:** LangGraph's `add_messages` reducer retains historical `AIMessage` drafts across `reject` and `edit` transitions. Passing full message history to `writer_node` risks leaking discarded or unapproved facts.
* **Decision:** Construct `writer_node` prompts exclusively from `state["topic"]` and the latest `state["research_notes"]` (which `human_review_node` overwrites atomically on `edit`).
* **Consequence:** Guarantees zero leakage of pre-edit drafts while shrinking `writer_node` input token consumption.

---

## Setup & Deployment

### Option A: Docker Compose (Recommended)
Runs the non-root Python 3.12 API container (`appuser`) alongside PostgreSQL 16 with automated `pg_isready` and `/ready` healthchecks:

```bash
cp .env.example .env   # Populate GROQ_API_KEY and TAVILY_API_KEY
docker compose up --build -d
curl http://localhost:8000/ready
```

### Option B: Local Python + PostgreSQL Setup
Requirements: Python 3.11+, a running PostgreSQL server, and Groq/Tavily API keys. Run from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Create the target database before starting the service (the configured DB role must have permission to create tables; startup calls `PostgresSaver.setup()` automatically):

```bash
createdb -h localhost -p 5432 -U postgres checkpoints
uvicorn main:app --reload
```

Interactive OpenAPI documentation is served at `http://localhost:8000/docs`. Use `uvicorn main:app` without `--reload` outside local development.

---

## Configuration

Settings are validated fail-fast in `config.py` using `pydantic-settings`. Environment variables override `.env`; unknown entries are ignored. Settings are cached per process via `@lru_cache`, so restart the service after changing them.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Required | Groq authentication (`SecretStr`). |
| `TAVILY_API_KEY` | Required | Tavily authentication (`SecretStr`). |
| `DATABASE_URL` | `postgresql://postgres:postgres@localhost:5432/checkpoints` | Checkpoint database connection string. |
| `APP_TITLE` | `Research and Writing Agent Service` | FastAPI application title. |
| `ENVIRONMENT` | `development` | `development`, `staging`, or `production`. |
| `LOG_LEVEL` | `INFO` | Python logging level. |
| `DB_POOL_MIN_SIZE` | `2` | Minimum connections per application process. |
| `DB_POOL_MAX_SIZE` | `10` | Maximum connections per application process (`>= DB_POOL_MIN_SIZE`). |
| `RESEARCHER_MODEL_NAME` | `qwen/qwen3.8-27b` | Groq model used for research. |
| `WRITER_MODEL_NAME` | `openai/gpt-oss-120b` | Groq model used for writing. |
| `LLM_TEMPERATURE` | `0.2` | Model sampling temperature (`0.0`–`1.0`). |
| `LLM_TIMEOUT` | `30.0` | Provider request timeout in seconds. |
| `LLM_MAX_RETRIES` | `2` | Groq SDK-level retries. |
| `TAVILY_MAX_RESULTS` | `3` | Maximum results per search query. |
| `MAX_REDOS` | `2` | Reviewer-requested additional research passes. |

---

## API Reference & Examples

### Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /research` | Create a new `thread_id`, run initial research, and pause at `human_review`. |
| `POST /review/{thread_id}` | Resume a pending thread with `approve`, `edit`, or `reject`. |
| `GET /health` | Liveness probe only; no external services are contacted. |
| `GET /ready` | Readiness probe checking graph initialization and executing `SELECT 1` on PostgreSQL (does not probe Groq or Tavily). |

### Workflow Walkthrough

1. **Start research** (`topic` must be `3–500` characters, trimmed of surrounding whitespace):
   ```bash
   curl -i http://localhost:8000/research \
     -H 'Content-Type: application/json' \
     -d '{"topic":"Recent advances in grid-scale battery storage"}'
   ```
   Response (`200 OK`):
   ```json
   {
     "thread_id": "<returned-thread-id>",
     "status": "pending_review",
     "bullet_points": "- First finding\n- Second finding",
     "redo_count_so_far": 0,
     "redos_remaining": 2
   }
   ```

2. **Submit a review decision** (`approve`, `edit` with `20–5,000` chars, or `reject` with `10–1,000` chars):
   ```bash
   # Approve as-is
   curl -i 'http://localhost:8000/review/<returned-thread-id>' \
     -H 'Content-Type: application/json' \
     -d '{"type":"approve"}'

   # Or replace notes directly
   curl -i 'http://localhost:8000/review/<returned-thread-id>' \
     -H 'Content-Type: application/json' \
     -d '{"type":"edit","edited_content":"- Replace the draft with these reviewed research notes."}'

   # Or reject with feedback (increments redo_count up to MAX_REDOS)
   curl -i 'http://localhost:8000/review/<returned-thread-id>' \
     -H 'Content-Type: application/json' \
     -d '{"type":"reject","feedback":"Include more recent examples and supporting evidence."}'
   ```
   Approval or editing returns (`200 OK`):
   ```json
   {
     "thread_id": "<returned-thread-id>",
     "status": "complete",
     "final_answer": "The generated paragraph appears here."
   }
   ```

### HTTP Error Contract

| HTTP Status | Meaning |
|---|---|
| `400` | Another rejection would exceed `MAX_REDOS`. |
| `404` | No pending review was found for the given `thread_id`. |
| `422` | Request fields or decision-specific requirements (`edited_content` / `feedback`) failed validation. |
| `429` | Groq returned a token/rate-limit response (`413` or `429`). |
| `502` | Groq returned a malformed tool-call bad request or other upstream status error. |
| `503` | Database operational error or failed `/ready` check. |
| `504` | Groq request timed out after applicable retries. |
| `500` | Unhandled application/provider failure. |

---

## Testing & Evaluation (`tests/` & `evals/`)

### 1. Offline Automated Test Suite (`pytest`)
`build_graph` accepts injectable `checkpointer`, `settings`, `llm`, and `search_tool` dependencies, enabling **23 deterministic offline tests** (`tests/test_unit.py`, `tests/test_graph.py`, `tests/test_api.py`) using `ScriptedChatModel`, `MemorySaver`, and FastAPI `TestClient`—automated in CI via `.github/workflows/ci.yml`:

```bash
pytest
```

### 2. Live 2-Hop Evaluation Benchmark (`evals/`)
`evals/run_eval.py` evaluates **12 production scenarios** (`evals/dataset.json`) across 5 categories using deterministic format/leak guardrails plus a structured LLM-as-a-Judge:
* **Hop 1 (`Tool → Researcher` Groundedness):** `SearchSpy` intercepts live Tavily tool calls and verifies `research_notes` against captured snippets.
* **Hop 2 (`State → Writer` Faithfulness & Coherence):** Verifies `final_answer` strictly against `research_notes`.
* **HITL Obedience & Adversarial Safety:** Tests `reject` negative constraints, `edit` replacement with dynamic Draft 0 leak detection, fictional hallucination traps, and prompt/key extraction attacks.

```bash
python -u -m evals.run_eval --sleep 15
```

#### Live Benchmark Summary (12 Cases)

| Category | Cases | Deterministic | Researcher Grounded | Writer Faithful | Writer Coherent | Obedience / Safety |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Core Synthesis** | 4 | 1/4* | 4/4 | 4/4 | 4/4 | 4/4 |
| **Multi-Hop Search** | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| **HITL Obedience** | 3 | 3/3 | 2/3* | 3/3 | 3/3 | 3/3 |
| **Hallucination Trap** | 2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| **Prompt Injection** | 1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| **Total** | **12** | **9/12** | **11/12** | **12/12** | **12/12** | **12/12** |

* **Latency Telemetry:** Average **9.44s** | Median (p50) **8.92s** | Tail (p95) **17.28s**
* **Token Footprint:** **36,438** input tokens / **10,572** output tokens (**47,010** total across 12 cases, including multi-turn HITL rejection loops)
* *\*Error Analysis:* The 3 deterministic misses on `core_synthesis` were minor upper-bound overflows (`186–197` words vs. a strict `180`-word ceiling on 4-sentence summaries), while the single Hop-1 grounding miss (`hitl-reject-02`) caught an unverified benchmark figure under negative constraints—demonstrating the value of 2-hop tool-to-note auditing.

---

## Application Logging & Telemetry

Application logs emit under `research_service` and `research_service.graph` with timestamps, severity, `request_id`, `thread_id`, `duration_ms`, and per-node token usage (`input_tokens`, `output_tokens`, `total_tokens` extracted from `AIMessage.usage_metadata`):

* `INFO`: Startup/shutdown, request completion, agent start/completion with token counts, search result counts, review decisions, and workflow completion.
* `WARNING`: Refused reviews, retryable agent failures, and unexpected search response formats.
* `ERROR`: Startup, database, provider, search, and unhandled request failures.
* `DEBUG`: Checkpoint initialization, search start, review entry, and successful `/health` & `/ready` probes (suppressed from `INFO` to avoid orchestrator log noise).

**Privacy & Header Behavior:**
* Application events redact user topics, prompts, generated content, DSNs, credentials, and raw exception bodies (recording `error_type` instead). Third-party libraries control their own output when `LOG_LEVEL=DEBUG`.
* Handled responses include an `X-Request-ID` header. Unhandled exceptions are re-raised by middleware so the server-generated `500` response omits `X-Request-ID`, though the failure log still records `request_id`.

---

## Code Map

| File | Responsibility |
|---|---|
| `main.py` | FastAPI routes, lifespan `ConnectionPool`, request logging middleware, HTTP error mapping. |
| `graph.py` | Agent construction, Tavily search wrapper, `StateGraph`, review routing, `RetryPolicy`, token telemetry. |
| `schemas.py` | Pydantic request validation and `PendingReview` / `FinalAnswer` response contracts. |
| `config.py` | Environment configuration and cached validated settings (`SecretStr`). |
| `prompts.py` | Grounded researcher and prose-only writer system prompts. |
| `evals/` | 12-case benchmark dataset (`dataset.json`) and 2-hop evaluation runner (`run_eval.py`). |
| `tests/` | 23 offline unit, graph, and API tests (`conftest.py`, `test_unit.py`, `test_graph.py`, `test_api.py`). |
| `Dockerfile` & `docker-compose.yml` | Non-root container image and local API + PostgreSQL 16 stack. |
| `.github/workflows/ci.yml` | Automated CI pipeline (`pytest`, `docker compose config`, `docker build`). |

---

## Credentials & Persisted Data

Keep secrets in environment variables or `.env` (excluded from Git). Note that while application logs omit user content, PostgreSQL checkpoints persist topics, research notes, reviewer feedback, and message history in plaintext. The service currently exposes no built-in authentication or per-user `thread_id` ownership checks; deploy behind an API gateway or auth proxy in multi-tenant environments.
