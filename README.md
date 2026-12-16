# Autonomous Enterprise AI Analytics Platform

An agentic analytics and research platform. Business users ask questions in natural language and get
reliable, evidence-backed answers: text, tables, charts or full reports, drawn from SQL databases,
internal documents and the public web.

It handles requests like:

- "Show me total revenue by region for the last six months."
- "Revenue dropped 15% last quarter. Find the contributing regions, analyze why, and chart it."
- "Compare our product performance with three competitors and prepare a report."
- "What is our refund policy for enterprise customers?"

The company in the demo, **Nimbus Analytics**, is fictional. Its data is synthetic, with patterns
planted on purpose so the agent has real findings to discover. Its competitors are real companies, so
market research uses genuine public information.

See [docs/architecture.md](docs/architecture.md) for the component and workflow diagrams.

## Status

| Milestone | Status |
|---|---|
| 1. Foundation: stack, config, LLM client, CI | Done |
| 2. Synthetic data: Postgres CRM, Oracle finance, DuckDB warehouse, PDFs | Done |
| 3. Tools: semantic layer + text-to-SQL, RAG, web research, sandbox, charts, reports | Done |
| 4. LangGraph agent: planning, execution, retries, fallbacks, checkpoints | Done |
| 5. Validation and completion judge | Done |
| 6. FastAPI + Streamlit UI | Done |
| 7. Evaluations and observability | Done |
| 8. Demos and polish | Planned |

## Tech stack

| Concern | Choice |
|---|---|
| Orchestration | LangGraph |
| LLM access | LiteLLM (any provider), default `gpt-4o-mini` |
| Structured data | PostgreSQL 16, Oracle Database Free 23ai, DuckDB |
| Document search | pgvector + Postgres full-text, fused with RRF; local `fastembed` embeddings and `flashrank` reranking |
| Cache | Redis |
| Observability | Arize Phoenix (OpenTelemetry) |
| UI / API | Streamlit, FastAPI |
| Tooling | uv, ruff, mypy (strict), pytest, GitHub Actions |

## Quickstart

Requires Docker and [uv](https://docs.astral.sh/uv/).

```bash
make setup     # install dependencies, create .env from .env.example
# edit .env: set OPENAI_API_KEY, or GEMINI_API_KEY / OPENROUTER_API_KEY plus the
# LLM_*_MODEL variables (.env.example lists free OpenRouter models that need no credits)
make up        # start Postgres, Oracle, Redis, Phoenix
make health    # check every service; add an LLM ping with:
uv run python -m analytics_platform.healthcheck --llm
make data      # generate and load all synthetic data, then index the PDFs (~15 seconds;
               # the first run also downloads ~100 MB of embedding/reranking models)
make sandbox   # build the isolated Python analysis image
make ask Q="Why did revenue drop last quarter?"   # ask the agent (AS=emea.sales to switch user)
make api       # the agent API on http://127.0.0.1:8000 (interactive docs at /docs)
make ui        # the chat UI on http://localhost:8501 (in a second terminal)
make check     # lint, type check, unit tests (offline)
uv run pytest -m integration   # tests against the running databases
```

## Synthetic data

`make data` simulates about three years of Nimbus Analytics history, relative to today, and loads it
into three systems, the way an enterprise's data is actually spread out:

| System | Contents |
|---|---|
| Postgres `crm` schema | customers, subscriptions, price history, sales opportunities, support tickets |
| Oracle `finance` schema | invoices, refunds and SLA credits, monthly budgets |
| DuckDB warehouse | star schema built by an ETL from the two systems above: `fact_revenue`, `fact_budget`, and dimensions for date, region, product and customer |
| `data/documents/` | 15 PDFs: policies, memos, an incident postmortem, a quarterly review, product guides |
| `data/web_fixtures/` | offline web snapshot on `.example` domains: competitor press release, outage news, analyst report, illustrative vendor profiles, a forum thread, and a blog with planted prompt injection |

The last complete quarter contains a planted revenue drop of about 15%. It is driven by EMEA (a
Professional edition price increase) and APAC (a platform outage and a competitor promotion). The
evidence is spread across all of the systems above, so finding the causes takes SQL, documents, or
both. All document figures are computed from the data, so documents and databases always agree.

The expected answers are written to `data/generated/answer_key.json` for evaluations. The agent's
tools never read that file.

Host ports: Postgres `55432`, Oracle `51521`, Redis `56379`, Phoenix UI
[localhost:6006](http://localhost:6006).

## Tools

Each tool enforces the caller's permissions itself (the demo users are in
`src/analytics_platform/security.py`), returns citations, and raises classified errors
(`transient`, `invalid_input`, `permission`, `timeout`, `unavailable`, ...) so the agent can decide
whether to retry, repair, fall back or report.

**SQL** (`tools/sql/`). Questions are first mapped to governed metrics in
`semantic_layer/metrics.yaml` (net revenue, refunds, budget, ...), which compile to parameterised
warehouse SQL. Relative periods ("last 6 months", "last quarter") resolve against the warehouse's
data date, and every interpretation is reported back as an assumption. Questions the metrics can't
express fall back to LLM-written SQL on any of the three databases, which must pass a `sqlglot`
guard: one `SELECT`, allowlisted tables, no file/session/sleep functions, enforced row limit. The
databases are a second line of defence: read-only roles, statement timeouts, and Postgres
row-level security that limits a regional user to their region's rows.

**Documents** (`tools/rag/`). PDFs are parsed into sections using font sizes, chunked by section,
embedded locally and stored in pgvector with their ACL, version and status. Retrieval runs vector
and keyword search, fuses them with reciprocal rank fusion, and reranks with a cross-encoder.
Postgres row-level security filters chunks by the user's groups, and superseded versions are
excluded unless asked for. A three-level evidence check (strong / weak / none) skips the LLM
entirely when nothing relevant is accessible. Answers must cite passage ids with word-for-word
quotes, which are verified; unverifiable claims are repaired once, then dropped.

**Web research** (`tools/web/`). The LLM drafts search queries, and an egress guard refuses any
query containing internal document ids, record ids, money amounts or confidentiality markers.
Search tries Tavily (if `TAVILY_API_KEY` is set), then free engines via `ddgs`, then an offline
snapshot written by `make data` (`WEB_MODE=fixtures` uses only the snapshot, for evals and CI).
Pages are fetched with SSRF protection on every redirect (no private, loopback or cloud-metadata
addresses) and a size cap, and the main text is extracted with `trafilatura`. All web content is
untrusted: hidden elements are stripped, and sentences addressed to an AI ("ignore previous
instructions", "you are now ...") are removed and flagged, which halves the source's credibility.
Each source is scored on credibility (vendor, analyst, press, reference, blog, forum), recency
and relevance. Findings must quote their sources word for word, like document answers. Searches
and pages are cached in Redis for a day, and a page that can't be fetched falls back to its
search snippet, marked as such.

**Python analysis** (`tools/sandbox/`). For calculations SQL can't express (growth decomposition,
correlations, statistics), the LLM writes pandas code that runs in a throwaway Docker container
with no network, a read-only filesystem, a non-root user, no capabilities, and memory, CPU,
process and time limits. Before anything runs, an AST check allows only analysis libraries
(pandas, numpy, scipy, standard maths) and rejects file, process and introspection access. Data
goes in on stdin and the result comes back on stdout. Failed code is repaired up to twice using
the error message.

**Charts** (`tools/charts.py`). Chart specs are validated against the data's columns, and a chart
type is suggested from its shape: lines for time series, grouped bars for current-vs-previous
comparisons. Specs compile to Vega-Lite, which is shown interactively in the UI and rendered to
PNG/SVG for reports.

**Reports** (`tools/report/`). A report is summary, sections, tables, charts and numbered sources.
A checker rejects citations to missing sources, unused sources and empty sections. Reports render
to HTML (autoescaped, charts inline as SVG) and PDF, and are saved under `data/artifacts/reports/`.

## Agent

The agent (`agent/`) is a LangGraph graph. It works in eight stages:

1. It classifies the request as a data query, root-cause analysis, market research, document
   question or out of scope.
2. If the request can't be answered sensibly as stated, it pauses with one clarifying question,
   then resumes from its Postgres checkpoint once the user replies. Missing time periods or
   regions don't count: defaults are applied and reported as assumptions.
3. Simple requests get a fixed one-tool plan with no planner call. Everything else is planned by
   the LLM as a dependency graph of tool steps, together with an **answer contract**: the items a
   complete answer must contain.
4. A deterministic checker validates the plan: known tools, earlier dependencies only, charts
   and analyses fed by tables, no internal data in web queries, and every contract item covered.
   A bad plan is sent back once with the problems; invalid steps that remain are dropped and
   recorded as gaps.
5. The executor runs independent steps in parallel. Document steps search with several short
   phrases (written by the planner, or rewritten from the question), because "APAC outage"
   finds the postmortem where a long "why did revenue drop?" question does not. Each result is
   checked before anything reads it: personal details are removed, rows outside the user's
   regions reject the step, and document or web answers without quoted support are rejected.
6. A synthesiser writes the answer from the evidence only. It cites each quoted document or web
   claim on its own (`[S2.1]`), so every fact points to the document it came from. Citations
   become numbered sources, and reports are rendered to HTML/PDF.
7. The draft is validated before anyone sees it:
   - every figure must appear in the evidence, allowing for rounding ($4.32M, -28.7%);
   - figures must be cited;
   - a judge model looks for unsupported statements, such as a market trend presented as the
     cause of a company result.
   A failing draft is rewritten once with the problems listed. Statements that still fail are
   removed and reported as warnings.
8. A deterministic completion judge decides whether the answer is complete. A contract item is
   met only when evidence found for it is cited in the answer, or shown as its table or chart.
   If no evidence covered an item, the agent plans one more round of steps for it.

Failures degrade the answer instead of breaking it:

- Transient errors are retried with backoff.
- A database that keeps failing trips a circuit breaker.
- If Oracle is down, SQL falls back to the other sources.
- Steps whose inputs failed are skipped.
- Per-request budgets (tool calls, LLM calls, cost, time) stop runaway work.
- If the model fails while writing the answer, the gathered tables and sources are still
  returned.

Whatever could not be done is listed as a gap in a partial answer. Each answer also lists the
checks it passed, for example "All 9 figures match the evidence". See
[docs/architecture.md](docs/architecture.md#the-graph-as-built) for the graph.

## API and UI

The API (`api/`, FastAPI) runs each question as a background job:

| Endpoint | Purpose |
|---|---|
| `POST /jobs` | Start a job for a question; returns at once with the job id (202). |
| `GET /jobs/{id}/events` | Progress as server-sent events: `status`, `trace` (one per agent step), `result`, `error`. Reconnect with `Last-Event-ID` or `?after=` to resume without repeats. |
| `POST /jobs/{id}/reply` | Answer the agent's clarifying question; the same job continues. |
| `GET /jobs/{id}`, `GET /jobs` | The job with its full result (answer, plan, step runs, evidence, trace), or your recent jobs. |
| `GET /jobs/{id}/report.pdf` / `.html` | Download the generated report. |
| `GET /audit` | Recent agent runs across users, from the audit log (leadership only). |
| `GET /users`, `GET /health` | Demo users and service status. |

Demo sign-in is an `X-Demo-User` header (`finance.admin`, `emea.sales` or `employee`). Jobs and
reports are visible only to the user who started them. A real deployment would validate an OIDC
token in the same place; every tool already enforces permissions from the resulting user
context. At most `API_MAX_CONCURRENT_JOBS` agents run at once (2 by default, for free LLM tiers);
the rest wait in a queue.

The UI (`ui/`, Streamlit) is a chat that only talks to the API:

- Pick a demo user in the sidebar to see how access changes the answers.
- Progress shows live while the agent works.
- Answers show a status and confidence badge, the text with numbered sources, charts, tables
  and report downloads.
- A clarifying question appears in the chat; the next message answers it.
- **Checks, assumptions and gaps** lists what validation checked and what is missing.
- **Agent trace** shows each plan step and its outcome, the SQL and analysis code that ran, and
  usage (LLM calls, tool calls, cost, rewrites).

## Evaluations and observability

### Golden datasets and runners

Golden datasets live in `evals/datasets/` (YAML). Each suite has a runner that calls the same
code the agent uses:

| Suite | Items | What is scored |
|---|---|---|
| `routing` | 26 | Request type (all five), output format, and whether a vague request asks for clarification. |
| `sql` | 13 | Execution accuracy: the SQL tool's result must contain the result of a hand-written reference query (same rows; numbers within 0.1%; extra columns allowed). Includes a row-level-security item and a free-form SQL item. |
| `documents` | 22 | Retrieval recall@5 and MRR; access-control leaks; superseded versions retrieved. Answers: answered or declined as expected, fact recall, figures from a superseded policy (`must_not`), faithfulness (share of quoted claims that verify), and citation precision. |
| `agent` | 8 | End to end, across all four request types plus a refusal, a clarification and a report: status, request type, fact recall, expected sources, and a judge-model rubric (accuracy, completeness, citations, clarity, 1 to 5). |

```bash
make eval-offline            # retrieval + access control, no LLM calls
make eval SUITE=routing      # routing | sql | documents | agent | all
uv run python -m analytics_platform.evals --suite agent --ids e2e-doc-01 --no-rubric
```

Each run writes `evals/results/<suite>.json` (every item's scores and details) and regenerates
[`evals/results/SUMMARY.md`](evals/results/SUMMARY.md). CI never calls an LLM. The unit tests run
the runners with `FakeLLM` and check that the golden files are valid. The live routing eval is a
manually started GitHub workflow (`.github/workflows/evals.yml`).

### Results

Measured on the free OpenRouter tier (`nvidia/nemotron-3.5-super-vl:free`); December 2026:

| Suite | Result |
|---|---|
| Routing | 26/26: request type 100%, output format 100%, clarification 100% |
| Text-to-SQL | 10/10 scored items exactly right (all through the semantic layer). 3 items were not scored: the free tier's daily request limit ran out. |
| Retrieval (no LLM) | recall@5 96%, MRR 94%, 0 access-control leaks, 0 superseded versions retrieved (20/22 items pass) |
| Document answers | Not run yet (daily free-tier limit): `make eval SUITE=documents` |
| End to end + rubric | Not run yet (daily free-tier limit): `make eval SUITE=agent` |

What the evals found and changed:

- **A semantic-layer bug.** "Refunds by refund reason" returned an extra row with a NULL reason,
  because invoices have no reason. Grouped metric queries now drop rows where every metric is
  NULL; a regression test covers it.
- **Retrieval merging.** When the agent searches with several short phrases, results were merged
  by raw relevance score. One phrase's near-duplicate matches (score 1.0) could push out
  everything another phrase found (0.5). Each phrase now keeps its two best passages.
- **A known gap.** For a broad question about EMEA and APAC events, retrieval finds the pricing
  memo and the outage report but not the competitor field memo. The reranker scores that memo
  near zero for generic phrases like "competitor promotion"; it is found for "Orbit CRM
  promotion". Root-cause answers then rely on the sales battlecard. The item stays in the golden
  set as a failing case.

### Tracing and audit

- **Tracing:** `TRACING_ENABLED=true` sends OpenTelemetry traces to Phoenix
  (http://localhost:6006, project `nimbus-agent`). One trace per run: every LangGraph node, every
  LiteLLM call (prompt, tokens, latency) and a TOOL span per plan step (input, output summary,
  attempts, status).
- **Audit log:** every finished run (API job or CLI question) appends a record to Postgres
  `audit.agent_runs`. It holds who asked, under which groups and region scope; the request type,
  status and confidence; each step's tool and outcome; cited sources; the SQL that ran; LLM and
  tool calls, cost and duration; gaps, checks and any crash. `GET /audit` lists recent records,
  for leadership only.

## Cost

Built to run for a few dollars in total:

- Embeddings and reranking run locally on CPU.
- LLM responses at temperature 0 are cached in Redis, so repeated demos are nearly free.
- Model tiers send routing and classification to the cheapest model.
- CI and unit tests use `FakeLLM` and never call a paid API.
- The full eval set is about 150 LLM calls; cached responses make re-runs free.

## Project layout

```
src/analytics_platform/
  config.py        settings from environment / .env
  healthcheck.py   service connectivity check
  llm/             LLM client: tiers, retries, fallback, cache, usage tracking, FakeLLM
  security.py      user context: groups, region scope, demo users
  agent/           LangGraph graph, planning checks, step execution, rendering, checkpoints, CLI
  api/             FastAPI gateway: background jobs, SSE progress, reports, audit endpoint
  ui/              Streamlit chat client
  observability/   Phoenix tracing (OpenTelemetry), audit log
  evals/           golden-dataset loader, scoring, runners, results report, CLI
  reliability/     retries with backoff, circuit breaker
  tools/sql/       semantic layer compiler, period resolver, SQL guard, data sources, SQL tool
  tools/rag/       PDF parsing, chunking, embeddings, pgvector store, hybrid retrieval, Q&A
  tools/web/       search providers, safe fetching, sanitiser, source scoring, research tool
  tools/sandbox/   code checks, isolated runner, Docker/subprocess backends, analysis tool
  tools/charts.py  chart specs, suggestions, Vega-Lite rendering
  tools/report/    report model, citation checks, HTML/PDF rendering
semantic_layer/    governed metric and dimension definitions
evals/datasets/    golden datasets (routing, sql, documents, agent)
evals/results/     latest eval results per suite, SUMMARY.md
src/data_gen/      synthetic data: simulation, Postgres/Oracle loaders, warehouse ETL, PDFs
infra/postgres/    database init (schemas, pgvector, read-only analyst role)
infra/sandbox/     analysis sandbox image
docs/              architecture and design decisions
tests/             unit tests (offline); tests/integration needs the compose stack
```
