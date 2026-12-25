# Data Analysis Agent

[![CI](https://github.com/samruk-code/agentic-data-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/samruk-code/agentic-data-analyst/actions/workflows/ci.yml)
![Status: early development](https://img.shields.io/badge/status-early%20development-orange)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

An agentic system that turns natural-language questions into multi-step analytical workflows. It inspects schemas, writes and runs SQL and Python, renders charts, and returns an interpreted answer. It is read-only by design.

> **Status:** early development. The agent answers questions in the browser or in a command-line chat. It handles follow-up questions, finds the right tables among 32, and saves conversations. Python runs in a sandbox, personal data needs your approval, and every step is logged. See [ROADMAP.md](ROADMAP.md) for the phased build plan and current progress.

## Why this exists

A static API runs a predefined query, and a dashboard shows pre-built charts. Neither can answer something like:

> "Why did our conversion rate drop last Tuesday, and is it correlated with the deployment we shipped that morning?"

That takes an agent that decides which tables matter, joins data it has never seen, runs exploratory code, interprets the output, and decides whether to dig deeper. This project builds that agent, with safety, evaluation, and cost control treated as first-class concerns.

The design follows the system-design write-up in [`system-design/Design a Data Analysis Agent.pdf`](system-design/Design%20a%20Data%20Analysis%20Agent.pdf).

## Features (target)

- **Conversational analysis:** multi-turn refinement ("now filter to enterprise customers", "break that down by region")
- **Multiple sources:** a connected SQL database, or uploaded CSV, Parquet, JSON, and Excel files
- **Rich outputs:** narrative summaries, tables (inline or CSV), charts, inspectable generated code, downloadable reports
- **Streaming progress** over Server-Sent Events ("Fetching schema… Running query…")
- **Safe by construction:** AST-enforced SELECT-only SQL, sandboxed Python, prompt-injection and PII guardrails, append-only audit log
- **Measured quality:** golden-dataset evaluation, with a regression suite in CI

## Architecture

```
User query
   │
   ▼
API (FastAPI, SSE) ──► Context assembly ──► ReAct loop ──► Post-processing ──► Answer
                        │  history (Postgres) │  LLM picks a tool   │ PII scrub
                        │  schemas (vector)   │  observes result    │ format, charts
                        │  system prompt      │  repeats or answers │ audit log
                                              ▼
              ┌────────────────┬─────────────────┬──────────────┬────────────────┐
        schema_inspector  sql_query_runner  file_reader  python_executor  chart_renderer
```

**Pattern:** a single ReAct loop first, built with LangChain's `create_agent` (which runs on LangGraph). Limits, retries, summarization, and guardrails are added as middleware. Plan-and-Execute is a custom LangGraph graph, added only for complex queries once evaluation shows the simple loop failing.

**The five tools** (deliberately no more):

| Tool | Purpose |
|---|---|
| `schema_inspector` | Retrieves the most relevant table schemas and sample rows for a question |
| `sql_query_runner` | Read-only SELECT execution, with row cap and timeout |
| `file_reader` | Parses uploaded files into a schema summary and preview |
| `python_executor` | pandas/numpy/scipy/scikit-learn in an isolated sandbox |
| `chart_renderer` | Validated bar, line, and scatter charts from a structured spec |

**Key design decisions:**
- **`result_id` references:** tools pass data by ID, so DataFrames never enter the LLM context.
- **Model routing:** a frontier model for SQL, code, and synthesis; a small model for routing, summarization, and classification.
- **Layered memory:** working scratchpad, compressed conversation history, retrieved schema catalog, and long-term user memory.
- **Failure handling:** tool errors become observations so the model can self-correct, with a 3-retry cap and loop detection.
- **Untrusted data:** values from the database are treated as untrusted input, not as instructions.

## Tech stack (planned)

| Area | Choice |
|---|---|
| Language / API | Python 3.11+, FastAPI, SSE (fed by LangGraph streaming) |
| Agent framework | LangChain 1.x (`create_agent`, `@tool`, middleware) |
| Orchestration | LangGraph 1.x (state, checkpoints, interrupts, Plan-and-Execute graph) |
| LLMs | Gemini (Google AI Studio free tier) via `langchain-google-genai` for development; Claude via `langchain-anthropic` as an option. LangChain chat models keep it provider-agnostic |
| State | Postgres (conversation checkpoints via `langgraph-checkpoint-postgres`, long-term memory store, audit log), Redis (result cache, job queue) |
| Retrieval | pgvector via `langchain-postgres`: hybrid dense + Postgres full-text search over a schema catalog. The embedding model runs locally with `fastembed` |
| Guardrails | LangChain middleware: PII, human-in-the-loop, call limits, plus custom injection checks |
| SQL safety | `sqlglot` AST validation, read-only DB role |
| Sandbox | Docker with no network, resource caps, and a seccomp profile |
| Tracing / evaluation | LangSmith (traces, datasets, experiments) |
| Jobs | RQ (Redis Queue), with the events of each question in a Redis stream |
| UI | Streamlit |

## Target metrics

| Metric | Target |
|---|---|
| Task completion rate | > 90% |
| Answer accuracy (deterministic queries) | > 95% |
| p95 latency, simple / complex | < 10s / < 60s |
| Time to first token | < 2s |
| Cost per request | < $0.10 typical, $0.50 hard cap |
| Successful injections / PII leaks | 0 |

Measured on 2026-12-25 with `gemini-3.5-flash-lite` and prompt `system_v5`, one run over the 43 golden questions:

| Metric | Result |
|---|---|
| Task completion | 95.3% (41 of 43) |
| Correct answer | 95.3% (41 of 43) |
| Right tools, in the right order | 100% |
| Queries with invented column or table names | 0% |
| Explanation, 1 to 5, judged by the same model | 4.8 |
| Tokens per question | 13,490 |
| Cost per question, at list price | $0.0049 |

With one run of 43 questions, a difference of a few points means little. `system_v4` scored the same, with other misses. The two misses of `system_v5`: it once counted only completed orders where any order was meant, which it got right in three more tries. And it gets a regression slope wrong with both prompts, because its query adds up all years instead of 2025. In the browser, the agent says what it will look at after 1.1 to 2.0 seconds, and the finished answer took 11 to 36 seconds (four trial questions). [docs/EVAL.md](docs/EVAL.md) explains how answers are scored.

## Getting started

You need [Docker](https://docs.docker.com/get-docker/) (running) and [uv](https://docs.astral.sh/uv/). uv installs the right Python version for you.

```bash
git clone https://github.com/samruk-code/agentic-data-analyst.git
cd agentic-data-analyst
cp .env.example .env           # then set GOOGLE_API_KEY (free from Google AI Studio)
docker compose up -d --wait    # Postgres + Redis + seeded demo dataset
uv sync                        # install dependencies
uv run pytest                  # check the setup, including the seeded data
```

If port 5432 or 6379 is already taken, change `POSTGRES_PORT` or `REDIS_PORT` in `.env`.

### Use it in the browser

```bash
uv run python -m app.users add alice --personal-data   # asks for a password
uv run python -m app.web                               # then open http://127.0.0.1:8501
```

You can upload files, watch each step, see the tables and the code behind an answer, rate it, and download a report as a PDF, or as a ZIP with the tables and code.

- `--personal-data` lets a user approve queries on personal data. `--no-database` and `--no-files` take a source away.
- Each user has their own conversations, files, and results.
- `app.web` starts three programs: the API, a worker, and the page. `--workers 2` answers two questions at once.
- They listen on this computer only. Before others use it, put a proxy with HTTPS in front, because passwords are sent as they are.
- Reloading the page logs you out. A running question goes on, and you find it again after logging in.

The API can also be used directly. Its documentation is at http://127.0.0.1:8000/docs while it runs:

| Request | What it does |
|---|---|
| `POST /auth/login` | Returns a token, for the header `Authorization: Bearer …` |
| `PUT /files/{name}` | Uploads a file. The body is the file |
| `POST /analyze` | Starts a question and returns a `job_id` |
| `GET /analyze/{job_id}/events` | Streams the progress as server-sent events. `Last-Event-ID` continues a broken stream |
| `GET /analyze/{job_id}/status`, `/result` | For clients that do not stream |
| `POST /analyze/{job_id}/review` | Approves or declines what the agent asks |
| `GET /sessions/{session_id}/messages`, `/report` | The history, and the report |

### Chat on the command line

```bash
uv run python -m app.cli
uv run python -m app.cli --as-of 2026-12-25 --question "Top 10 products by revenue last quarter, compared to the prior quarter"
```

- `/new` starts over, `/trace` shows the last turn's steps, `/context` shows what fills the model's context, and `/quit` exits.
- Ctrl+C cancels the current question. `/continue` picks up a cancelled or failed question from its last finished step.
- Conversations are saved in Postgres. `--resume` goes on with the latest one, and `--resume SESSION_ID` with a specific one, even if the process was killed in the middle of a question. A tool that was running at that moment runs again.
- Query results and charts are kept in `artifacts/` for 24 hours. Expired SQL and file results are produced again when a follow-up needs them.
- Conversations idle for 30 days are deleted when the chat starts, or with `uv run python -m app.maintenance`.
- The first start downloads a small embedding model (about 65 MB) to `~/.cache/fastembed`. It runs locally and needs no API key.
- Charts and the log are saved in `outputs/`.
- The first start also builds the Python sandbox, a Docker image of about 800 MB. That takes a few minutes. Without Docker, Python is switched off.
- The agent asks you before it reads personal data, such as customer names, and before it goes past 10 tool calls for one question. Without a terminal, the answer is no. `--confirm-python` makes it ask before each Python run too.
- `uv run python -m app.audit SESSION_ID` shows everything a session did.
- `--as-of` sets the date to treat as today. The demo data ends on 2026-12-31, so set it if you run this later.
- `LLM_MODEL` in `.env` selects the model. `LLM_SMALL_MODEL` can name a cheaper one, which reads each question and writes summaries. Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to send full traces, including query results, to LangSmith.

### Demo dataset

A synthetic shop with orders from 2024 through 2026. The core tables are `regions`, `customers`, `products`, `orders`, and `order_items`. Another 27 cover inventory, purchasing, shipping, payments, returns, marketing, support, web analytics, HR, and finance. It is generated by the SQL in `infra/postgres/init/`, needs no download, and is identical on every build. To look around:

```bash
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" "$POSTGRES_DB"'
```

The seed scripts run only when the database volume is empty. After changing them, rebuild with `docker compose down -v`, which **deletes the local database**, then `docker compose up -d --wait`.

The tools connect as a separate read-only role, `shop_reader`.

If your database has only the five core tables, add the others without rebuilding. Saved conversations are kept:

```bash
for file in 04_extended_schema 05_extended_seed; do
  docker compose exec postgres sh -c "psql -q -v ON_ERROR_STOP=1 -U \"\$POSTGRES_USER\" -d \"\$POSTGRES_DB\" -f /docker-entrypoint-initdb.d/$file.sql"
done
```

### Safety setup

A new database has the roles and the audit log already. For one that was created earlier, add them without rebuilding. The first command passes the new settings to Postgres and keeps your data:

```bash
docker compose up -d --wait
for file in 03_readonly_role 06_safety; do
  docker compose exec postgres sh -c "psql -v ON_ERROR_STOP=1 -U \"\$POSTGRES_USER\" -d \"\$POSTGRES_DB\" -f /docker-entrypoint-initdb.d/$file.sql"
done
```

### Schema search

`schema_inspector` shows the model only the tables that best match a question. It merges dense and full-text search. The index only ranks tables: columns and sample rows are read live, so the model never sees an outdated definition.

Measured on 40 hand-labelled questions over the 32 tables. Only the `tune` half was used to choose between variants:

| Questions | Search | recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|---|---|
| tune (20) | keyword (before) | 0.44 | 0.59 | 0.59 | 0.73 |
| tune (20) | dense | 0.50 | 0.72 | 0.80 | 0.79 |
| tune (20) | full text | 0.48 | 0.58 | 0.67 | 0.73 |
| tune (20) | hybrid | 0.58 | 0.78 | 0.82 | 0.86 |
| held_out (20) | keyword (before) | 0.40 | 0.52 | 0.54 | 0.63 |
| held_out (20) | dense | 0.55 | 0.82 | 0.86 | 0.89 |
| held_out (20) | full text | 0.42 | 0.68 | 0.71 | 0.82 |
| held_out (20) | hybrid | 0.62 | 0.76 | 0.79 | 0.96 |

Recall@k is the share of the needed tables among the first k. On the held-out questions, search finds 79% of them in the top 5, up from 54% with the old keyword search. Dense search alone found more there, but hybrid ranks a right table first more often. A cross-encoder reranker was tried and removed: it helped on the tuning questions but not on the held-out ones (recall@5 of 0.78), and added about 0.45 s per search. With 20 questions per half, differences of a few points are noise. Most misses on the tuning questions are tables needed only for a join; the keys shown with each schema name those.

The chat updates the index when it starts. To pick up schema changes without starting it, run the update every night, for example with cron:

```bash
uv run python -m app.index_schema    # embeds only new and changed tables
# 0 3 * * * cd /path/to/agentic-data-analyst && uv run python -m app.index_schema
```

If the index was last checked more than 24 hours ago, the agent is warned that new tables may be missing. `infra/catalog/query_patterns.toml` lists typical uses of each table, which help a question match words that are not in the schema.

### Development

```bash
uv run pre-commit install            # lint and format on every commit
uv run pytest -m "not integration"   # tests that don't need Docker
uv run python -m eval.retrieval      # schema search quality, compared to simpler searches
uv run pytest -m live                # a few tests on the real model; uses API quota
uv run python -m eval.run --judge    # the golden questions on the real model; about 250 API calls
```

CI runs the pre-commit hooks and the full test suite, on Python 3.11 and 3.12, for every pull request and every push to `main`. These need no secrets. With the repository secret `GOOGLE_API_KEY`, it also compares the critical questions with the last measured baseline. [docs/EVAL.md](docs/EVAL.md) explains how.

## Project layout (planned)

```
app/         API, CLI, and UI entry points
agent/       LangChain agent, LangGraph graphs, middleware, prompts, memory
tools/       the five tools as LangChain tools
eval/        golden dataset, runner, judge, red-team suite
infra/       database seed scripts, sandbox images, migrations
docs/        SAFETY.md, EVAL.md
tests/       unit and integration tests
system-design/   original design document
```

## Roadmap

Development is split into phases, each ending in something runnable:

1. **Tools layer:** the five tools, tested without an LLM
2. **ReAct loop:** the MVP agent in a CLI
3. **Memory and context management**
4. **Schema retrieval pipeline**
5. **Safety and guardrails**
6. **Evaluation framework**
7. **API, streaming, and UI**
8. **Advanced orchestration and optimization**
9. **Observability and operations**
10. **Portfolio packaging**

Full details and acceptance criteria are in [ROADMAP.md](ROADMAP.md).

## Safety model

The design assumes that the model can be hijacked, so what matters does not depend on it:

- **Read-only:** the database role can only `SELECT`.
- **Personal data:** the role cannot read those columns. You approve each query that needs them, and it runs under a second role.
- **Python:** each run gets a new container without network, files, or subprocesses.
- **Limits:** tool calls, rows, tokens, and cost are capped per session.
- **Audit log:** nothing runs that cannot be logged first.

Filters for hostile instructions and personal data in text come on top. A red-team suite checks all of this in CI. [docs/SAFETY.md](docs/SAFETY.md) has the threat model, the test for each protection, and the known gaps.

## License

Released under the [MIT License](LICENSE).
