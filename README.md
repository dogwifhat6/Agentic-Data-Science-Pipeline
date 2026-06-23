# Telecom Multi-Agent Data Assistant

A natural-language data assistant for a telecom dataset. You ask a question or
upload a CSV, and a **supervisor** routes the request to specialist agents that
query a Postgres database, run exploratory analysis in a live Jupyter kernel,
train and evaluate ML models, or load your file into the database — then a
verification layer checks the result and a synthesizer writes one grounded answer.

Built on [LangGraph](https://github.com/langchain-ai/langgraph), with a
provider-agnostic LLM layer (OpenAI or a local Ollama model), a deterministic
SQL safety guard, and a "verify, don't trust" philosophy throughout.

```
"what is the churn rate for month-to-month contracts?"      -> 42.7%
"store this CSV in the database and tell me its row count"  -> ingests + answers
"train a model to predict churn on this file"               -> EDA + research + model + verified verdict
```

---

## What makes it more than a SQL wrapper

The interesting parts are the guardrails, because LLMs left alone will confidently
report success they didn't earn. The system is built so that every claim is checked
against something real:

- **Verify, don't trust.** A *critic* reads the actual executed notebook cells and
  extracts the real metric instead of believing the agent's self-report. A
  deterministic check (`.fit(` present in the code) overrides the model on the
  binary "did it train?" question. The data agent probes live kernel state before
  running a cell, intercepting doomed steps (e.g. splitting before `X`/`y` exist).
- **Defense in depth on the database.** Three independent layers: a deterministic
  SQL guard that allows only single `SELECT`s (no LLM, can't be jailbroken), a
  locked-down `agent_user` role that the database itself refuses writes to, and a
  separate trusted admin path for the one place writes are intentional (CSV ingest).
- **Grounding over guessing.** The model is handed the live schema *and* the actual
  distinct values of low-cardinality columns, so it writes `Month-to-month`
  instead of guessing `Month-to-Month`. ML advice is grounded in a static knowledge
  base + the real EDA findings + web research, in that priority order.
- **Context plane vs data plane.** Large query results never enter an LLM prompt —
  they're exported to a CSV file the kernel reads directly. Only metadata (path,
  row count, columns) is ever shown to the model.
- **A learning loop.** Each problem (`dataset + target`) gets a history file of what
  was tried and how it scored — *verified by the critic, not self-reported* — so the
  researcher can repeat what worked and avoid what didn't on the next run.

---

## How a request flows

```mermaid
flowchart TD
    A([request]) --> SUP[supervisor]
    SUP -->|sql| SQL[SQL agent]
    SUP -->|data| DATA[data agent]
    SUP -->|ingest| ING[CSV ingest]
    SUP -->|done| SYN[synthesizer]
    SQL --> QA[QA / verify]
    QA -->|problem + retries left| SQL
    QA -->|ok / exhausted| SUP
    DATA --> SUP
    ING --> SUP
    SYN --> Z([final answer])
```

The supervisor classifies the request, routes to one worker, the worker writes its
result back into shared state, and control returns to the supervisor to decide
what's next. A step counter caps the loop so it can never run away.

---

## Architecture

**LLM layer (`llm/`)** — A provider contract (`base.py`) and concrete backends
(`providers.py`). Every provider returns the same normalized `LLMResponse`, so no
agent ever imports `openai` or `ollama` directly — they all call `get_llm()`.

**Database access (`db_access/`)**
- `postgres.py` — read-only queries as `agent_user`; renders the live schema +
  enum-like column values for grounding.
- `sql_guard.py` — deterministic statement guard (SELECT-only, no stacking, forces a
  row cap).
- `csv_export.py` — exports a full query result to CSV for the data plane handoff.
- `csv_ingest.py` — the trusted **write** path: loads a user CSV into a new table as
  admin, then grants `SELECT` to `agent_user` so the read-only agent can query it.

**Agents (`agents/`)**
- `sql_agent.py` — English → validated SQL → rows, with deterministic table targeting.
- `data_agent.py` — the flagship: an iterative loop that writes and runs notebook
  cells one at a time, reacting to real output. Caps runaway loops and verifies
  prerequisites before risky steps.
- `ml_researcher.py` — turns EDA findings + a tiered knowledge base + web research
  into concrete, grounded modeling guidance.
- `critic.py` — verifies the modeling result from the real cell outputs.

**Graph (`graph/`)** — `state.py` (the shared `AppState`), `supervisor.py` (routing +
the data/ingest node logic), `qa.py` (deterministic verification with one retry),
`synthesizer.py` (the final, grounded answer).

**Knowledge (`knowledge/`)** — `ml_knowledge.md` (static technique taxonomy),
`research_cache.md` (dynamic log of every synthesis), `problem_history.py` (verified
per-problem memory).

**Tools (`tools/`)** — the Jupyter kernel wrapper, web search, fixed EDA + chart
cells, and the notebook writer.

**Interface** — `app_ui.py`, a Streamlit app that is the frontend, the file-upload
front door, and the deployment entrypoint all in one.

---

## Project structure

```
telecom-agents/
├── app_ui.py                 # Streamlit UI (frontend + upload + entrypoint)
├── llm/
│   ├── base.py               # provider contract + normalized LLMResponse
│   └── providers.py          # OpenAI + Ollama backends
├── agents/
│   ├── sql_agent.py
│   ├── data_agent.py         # iterative notebook loop (flagship)
│   ├── ml_researcher.py
│   └── critic.py
├── graph/
│   ├── state.py
│   ├── supervisor.py         # routing + node wiring
│   ├── qa.py
│   └── synthesizer.py
├── db_access/
│   ├── postgres.py
│   ├── sql_guard.py
│   ├── csv_export.py
│   └── csv_ingest.py         # CSV -> table (trusted admin write)
├── tools/                    # kernel, web_search, fixed_eda, fixed_charts, notebook_writer
├── knowledge/
│   ├── ml_knowledge.md       # static knowledge base
│   ├── research_cache.md     # dynamic research log
│   ├── problem_history.py
│   └── history/              # per-problem verified memory (generated)
├── db/                       # schema.sql + load_data.py + dataset
├── exports/                  # generated CSVs (data plane)
├── test_*.py                 # isolated tests, one per component
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Tech stack

Python 3.12 · LangGraph · OpenAI / Ollama · PostgreSQL + MongoDB · psycopg2 ·
SQLAlchemy · pandas / NumPy / scikit-learn / matplotlib · Jupyter kernel
(`ipykernel` + `jupyter_client`) · DuckDuckGo search (`ddgs`) · Streamlit · Docker.

---

## Getting started

### Prerequisites
- Docker Desktop (Compose v2)
- An OpenAI API key (or a local Ollama server for the offline path)

### 1. Clone and configure

```bash
git clone <your-repo-url>
cd telecom-agents
cp .env.example .env        # set DB names/passwords (admin + agent_user, mongo)
```

### 2. Provide your API key

The Compose `app` service forwards `OPENAI_API_KEY` from your shell, so set it in the
**same terminal** you run Compose from:

```powershell
# PowerShell
$env:OPENAI_API_KEY="sk-..."
```
```bash
# bash/zsh
export OPENAI_API_KEY="sk-..."
```

> The key is injected when the container is **created**. If you set it after the
> container is already running, recreate it: `docker compose up -d --force-recreate`.

### 3. Bring up the stack

```bash
docker compose up -d --build      # postgres + mongo + app
```

### 4. Load the schema and dataset

```bash
# schema (creates tables + the read-only agent_user role)
docker compose exec -T postgres psql -U admin -d telecom < db/schema.sql

# dataset
docker compose exec app python db/load_data.py db/telco_churn.csv
```

### 5. Run the UI

Make sure the `app` service publishes port 8501 in `docker-compose.yml`
(`ports: ["8501:8501"]`), then:

```bash
docker compose exec app streamlit run app_ui.py --server.address 0.0.0.0 --server.port 8501
```

Open <http://localhost:8501>.

---

## Usage

### Web UI
Type a request (and optionally upload a CSV). Intent is auto-detected — no buttons.
You'll see a live node-by-node trace, the final answer, and a download for any
generated notebook.

- *"what is the average monthly charge per city?"* → SQL
- *"analyze this dataset and show key charts"* (with upload) → EDA + visualizations
- *"train a model to predict churn on this file"* (with upload) → full modeling pipeline
- *"store this file in the database and tell me how many rows it has"* → ingest, then query

### Command line
Each component has an isolated test runner:

```bash
docker compose exec app python test_supervisor.py "what is the churn rate for month-to-month contracts?"
docker compose exec app python test_sql_agent.py "average monthly charges per city"
docker compose exec app python -m db_access.csv_ingest db/telco_churn.csv my_table
```

---

## Security model

Agents connect to Postgres as `agent_user`, a role with `SELECT`-only privileges on
the source tables. Even if a generated query slipped past the SQL guard, the database
itself refuses any write. The guard adds a second, deterministic layer (single
`SELECT`, no statement stacking, enforced row cap). The only intentional writes —
ingesting a user's uploaded CSV — go through a separate trusted tool that connects as
admin, runs fixed parameterized DDL the LLM never authors, sanitizes all identifiers,
and grants read access back to `agent_user`.

---

## Status & roadmap

**Working today (local):** full stack in Docker, Streamlit UI, SQL Q&A with QA
retries, EDA/visualization, end-to-end ML training with a verifying critic and
per-problem learning memory, and CSV ingestion.

**Next:**
- **Kernel isolation.** The data agent currently runs LLM-generated Python inside the
  app container. Fine locally; before any public deployment the kernel needs its own
  locked-down container (no source mount, no outbound network, resource caps).
- **Deployment.** Target is a free always-free VM (Oracle Cloud) running
  `docker compose up`, initially as a private demo (behind Tailscale) until the kernel
  is isolated.
- **MongoDB worker.** Mongo is provisioned in the stack but not yet wired to an agent.

---

## License

_Add a license of your choice (e.g. MIT) here._
