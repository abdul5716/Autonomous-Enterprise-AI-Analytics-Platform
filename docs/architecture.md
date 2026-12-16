# Architecture

## Platform components

```mermaid
flowchart LR
    U[Business user] --> UI[Streamlit UI]
    UI --> GW[FastAPI gateway<br/>auth, RBAC, rate limit]
    GW --> ORCH

    subgraph ORCH[Agent orchestrator - LangGraph]
        IA[Intent and ambiguity analyzer]
        PL[Planner]
        EX[Executor]
        VA[Validators]
        SY[Synthesizer and report builder]
        CJ[Completion judge]
    end

    ORCH <--> ST[(Postgres<br/>checkpoints, audit log)]
    ORCH --> LLMGW[LiteLLM<br/>model routing, retries, fallback, cache]

    subgraph TOOLS[Tools]
        SQL[Text-to-SQL]
        RAG[Document retrieval]
        WEB[Web research]
        PY[Python sandbox]
        CH[Charts and reports]
    end

    EX --> TOOLS
    SQL --> SEM[Semantic layer<br/>metrics, fiscal calendar]
    SEM --> PG[(Postgres CRM)]
    SEM --> ORA[(Oracle finance)]
    SEM --> DW[(DuckDB warehouse)]
    RAG --> VEC[(pgvector + BM25<br/>with ACL metadata)]
    WEB --> EXT[Search APIs]
    ORCH --> OBS[Phoenix traces]
```

## Agent workflow

```mermaid
flowchart TD
    START([User question]) --> CTX[Load session context<br/>role, history, permissions]
    CTX --> INT[Intent analysis<br/>goal, metrics, time range, output type]
    INT --> AMB{Ambiguous?}

    AMB -- "High-impact" --> CLAR[Ask clarifying question]
    CLAR -->|User replies, resume from checkpoint| INT
    AMB -- "Low-impact" --> ASSUME[Apply default, record assumption]
    AMB -- Clear --> ROUTE
    ASSUME --> ROUTE

    ROUTE{Route}
    ROUTE -- "Single KB lookup" --> FAST_RAG[Fast path: RAG]
    ROUTE -- "Single metric" --> FAST_SQL[Fast path: SQL]
    ROUTE -- "Multi-step" --> PLAN

    FAST_RAG --> STEPVAL
    FAST_SQL --> STEPVAL

    PLAN[Planner: step DAG<br/>and answer contract] --> PCHK{Plan check<br/>permissions, budget}
    PCHK -- Rejected --> PLAN
    PCHK -- Approved --> NEXT

    NEXT[Executor: next ready steps,<br/>parallel where independent] --> TOOL[Invoke tool]
    TOOL --> RES{Outcome}

    RES -- "Transient error" --> RETRY[Backoff retry, max 3]
    RETRY --> TOOL
    RES -- "Semantic error" --> REPAIR[Self-correct, max 2]
    REPAIR --> TOOL
    RES -- "Persistent failure" --> FB{Fallback?}
    FB -- Yes --> ALT[Alternate tool or source]
    ALT --> TOOL
    FB -- No --> GAP[Record data gap]
    RES -- Success --> STEPVAL

    STEPVAL{Step validation} -- Fail --> REPAIR
    STEPVAL -- Pass --> SAVE[Save evidence]
    GAP --> SAVE

    SAVE --> MORE{More steps?}
    MORE -- Yes --> NEXT
    MORE -- No --> SYN

    SYN[Synthesize answer] --> OUTVAL{Output validation<br/>numbers, citations,<br/>groundedness, PII}
    OUTVAL -- "Fail, revisions left" --> SYN
    OUTVAL -- Pass --> DONE

    DONE{Completion judge:<br/>contract satisfied?}
    DONE -- "Gaps, budget left" --> REPLAN[Replan missing items]
    REPLAN --> PCHK
    DONE -- "Gaps, budget exhausted" --> PARTIAL[Partial answer with gaps]
    DONE -- Complete --> RENDER

    PARTIAL --> RENDER
    RENDER[Render: text, table, chart, report] --> DELIVER([Deliver with sources,<br/>assumptions, SQL, confidence])
```

### The graph as built

The LangGraph graph in `src/analytics_platform/agent/graph.py` implements this workflow. The
checks live in `agent/validation.py` and `agent/pii.py`.

```mermaid
flowchart TD
    S([question + user]) --> intent
    intent -- out of scope --> refuse --> E([END])
    intent -- "ambiguous (max 1 round)" --> clarify
    clarify -- "interrupt(): pause, checkpoint, resume with the reply" --> intent
    intent -- "document question / simple data query" --> fast_plan
    intent -- "root cause, research, reports" --> planner
    fast_plan --> plan_check
    planner --> plan_check
    plan_check -- "problems, replan budget left" --> planner
    plan_check -- "valid, or invalid steps pruned to gaps" --> executor
    executor -- "next wave of ready steps" --> executor
    executor -- "all steps done, failed or skipped" --> synthesize
    synthesize --> validate
    validate -- "major problems, 1 rewrite allowed" --> synthesize
    validate --> complete
    complete -- "items no evidence covered (1 extra round)" --> planner
    complete --> render --> E
    plan_check -- "extra round added nothing" --> render
```

**Step validation** runs in the executor on every result, before the synthesiser reads it:

- Personal details are replaced with `[removed]`: email, phone, card numbers (Luhn-checked), and
  national ids, plus whole columns named like `email` or `phone`. They never reach the
  synthesiser, which may be a third-party model, or the user.
- Rows for regions outside the user's scope fail the step, as defence in depth behind
  row-level security.
- Document and web answers without quoted claims fail the step.
- Truncated tables and non-finite values add warnings.

**Output validation** checks the draft:

| Check | How | Severity |
|---|---|---|
| Figures | Every number in the text must match a table cell, a number in the evidence text, or the question, within its displayed precision. Years, dates and small counts are skipped. | major |
| Citations | A sentence with a figure needs a citation; references must name evidence that was found. | minor |
| Grounding | A judge model (JUDGE tier) lists statements the evidence does not support, including correlation presented as cause. It runs after deterministic problems are fixed, to save calls. | major or minor |
| Personal data | Anything in the draft is redacted on render. | minor |

Major problems send the draft back once with the list. What still fails is removed sentence by
sentence and listed as a warning, and confidence is lowered.

**Completion** is decided in code, not by the synthesiser. A contract item is met when a step
planned for it, or one the draft says it used, found evidence, and that evidence is cited in
the answer or shown as a table or chart. Items with no evidence get one supplementary planning
round: the planner sees which steps ran and what they returned. Its new steps are renumbered,
and repeats of steps that already ran are dropped. Unmet items make the answer partial, with
the reason for each.

**Claim-level citations:** document and web evidence lists its quoted claims as `[S2.1]`,
`[S2.2]`. Each claim maps to the documents or pages behind it, so a cause cites its own source
rather than every document the step retrieved.

Each executor wave runs every step whose dependencies are done, concurrently. Inside a step:

- **Retries:** transient errors and timeouts are retried with exponential backoff and jitter.
  Permission, invalid-input and unavailable errors are not retried.
- **Circuit breaker:** a dependency that fails repeatedly is skipped for a cooldown. The breaker
  is shared across requests, and SQL databases have their own breakers.
- **Fallback:** if the CRM or finance database is down, free-form SQL runs again without it.
  Governed metrics always come from the warehouse, which holds a copy of both.
- **Skipping:** a step whose inputs failed, or returned nothing, is skipped and recorded.
- **Budgets:** each request has limits on tool calls, LLM calls, cost and time, checked before
  every wave. When one runs out, the remaining steps become gaps in a partial answer.

State is checkpointed in Postgres (schema `agent`) after every node. The deserialiser only
accepts the agent's own state types.

## API and job flow

Agent runs take from seconds to minutes, so the API never holds a request open for one. A
question becomes a background job, and the client follows its progress over server-sent events:

```mermaid
sequenceDiagram
    participant UI as Streamlit UI
    participant API as FastAPI
    participant JM as Job manager
    participant G as Agent graph
    UI->>API: POST /jobs {question} (X-Demo-User)
    API->>JM: submit
    JM-->>API: job (queued)
    API-->>UI: 202 {id}
    UI->>API: GET /jobs/{id}/events
    JM->>G: astream(updates), when a slot is free
    loop each node finishes
        G-->>JM: trace events
        JM-->>UI: event: trace
    end
    G-->>JM: done, or paused by interrupt()
    JM-->>UI: event: result, event: status (done / needs_clarification)
    opt clarification
        UI->>API: POST /jobs/{id}/reply
        JM->>G: Command(resume=reply)
        UI->>API: GET /jobs/{id}/events?after=N
    end
```

- **Event log:** each job keeps an ordered event log. A progress stream replays the log from
  `Last-Event-ID` (or `?after=`), then follows new events, with keep-alive comments every 15
  seconds. A dropped connection resumes without losing or repeating events.
- **Concurrency:** a semaphore caps concurrent agent runs (`API_MAX_CONCURRENT_JOBS`); the
  others wait, and the UI shows that they are queued.
- **Ownership:** jobs and report downloads are scoped to the user who started them. Other users
  get a 404, not a 403, so job ids reveal nothing.
- **Failures:** a crashed run becomes a `failed` job with a generic message; the details go to
  the server log only.
- **Persistence:** job records are in memory, capped at `API_MAX_JOBS` finished jobs. The agent's
  state is checkpointed in Postgres, so the graph itself is durable. A shared job store such as
  Redis would be the step to run several API replicas.

## Observability and evaluation

```mermaid
flowchart LR
    subgraph run["Agent run"]
        N[Graph nodes] --> S[Tool step spans]
        N --> L[LiteLLM calls]
    end
    run -- OTLP/HTTP --> PX[(Phoenix)]
    run -- one record per run --> AU[(Postgres audit.agent_runs)]
    G[Golden datasets<br/>evals/datasets/*.yaml] --> R[Eval runners]
    R -- same code paths --> run
    R --> RES[evals/results/*.json<br/>SUMMARY.md]
```

- **Tracing:** with `TRACING_ENABLED=true`, OpenInference instrumentors trace every LangGraph node
  and LiteLLM call (prompts, token counts, latency), and each plan step gets a TOOL span with its
  input, output summary, attempts and status; failed steps are marked as errors. Spans nest under
  the run, so one trace in Phoenix shows the whole plan. Off by default, so tests and CI emit
  nothing.
- **Audit log:** each finished run (API job or CLI question) appends one record to
  `audit.agent_runs`: user, groups and region scope; question and request type; status and
  confidence; each step's tool and outcome; cited sources; the SQL that ran; LLM and tool calls,
  cost, duration, gaps and validation checks; and the error, if the run crashed. Writing a record
  never fails the run it describes. Leadership can list recent records at `GET /audit`.
- **Evaluations:** the runners call the same functions the agent does (`classify_intent`,
  `SQLTool.ask`, `DocumentTool.search` and `ask`, the full graph), so a passing eval says
  something about production behaviour. Scoring is plain Python, apart from the report rubric,
  which uses the judge model.

## Key decisions

- **The completion judge is deterministic.** An "answer contract" (a checklist of what a complete answer
  needs) is created during intent analysis. The task is done when every item is backed by validated
  evidence, or recorded as a gap once the budget is spent. The LLM saying "done" is not enough.
- **A semantic layer sits between the LLM and the databases.** Metrics like revenue are defined once,
  so the SQL agent composes governed definitions instead of guessing join logic.
- **LLM calls go through one client** (`analytics_platform.llm`): model tiers (fast, strong, judge),
  retries on transient errors only, fallback models, a Redis response cache, and per-run cost tracking
  via `track_usage()`. Tests use `FakeLLM`, so CI never calls a paid API.
- **The agent's database role is read-only** (`analyst_ro`): enforced by Postgres, not by prompts.
