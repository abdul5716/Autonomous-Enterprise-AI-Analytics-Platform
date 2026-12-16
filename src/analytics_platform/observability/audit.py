"""Audit log: one append-only record per agent run.

Who asked what, under which permissions, which tools and sources were used, the SQL that ran,
the outcome, and the cost. Writing a record never fails the run it describes.
"""

import json
import logging
import uuid
from datetime import UTC, datetime
from typing import Literal, Protocol

import psycopg
from pydantic import BaseModel, Field

from analytics_platform.agent.service import RunResult
from analytics_platform.security import UserContext

logger = logging.getLogger(__name__)

SCHEMA = "audit"
Channel = Literal["api", "cli", "eval"]


class AuditRecord(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    channel: Channel
    user_id: str
    groups: list[str]
    region_scope: list[str] | None
    question: str
    job_id: str | None = None
    thread_id: str | None = None
    request_type: str | None = None
    status: str
    confidence: str | None = None
    duration_s: float
    llm_calls: int = 0
    tool_calls: int = 0
    cost_usd: float = 0.0
    tools: list[str] = []
    sources: list[str] = []
    sql: list[str] = []
    gaps: int = 0
    checks: list[str] = []
    error: str | None = None


def audit_record(
    result: RunResult | None,
    *,
    user: UserContext,
    question: str,
    channel: Channel,
    duration_s: float,
    job_id: str | None = None,
    error: str | None = None,
) -> AuditRecord:
    record = AuditRecord(
        channel=channel,
        user_id=user.user_id,
        groups=user.groups,
        region_scope=user.region_scope,
        question=question,
        job_id=job_id,
        status="error" if result is None else result.status,
        duration_s=round(duration_s, 2),
        error=error,
    )
    if result is None:
        return record
    answer, budget = result.answer, result.budget
    return record.model_copy(
        update={
            "thread_id": result.thread_id,
            "request_type": result.intent.request_type if result.intent else None,
            "status": answer.status if answer else result.status,
            "confidence": answer.confidence if answer else None,
            "llm_calls": budget.llm_calls if budget else 0,
            "tool_calls": budget.tool_calls if budget else 0,
            "cost_usd": round(budget.cost_usd, 6) if budget else 0.0,
            "tools": [
                f"{s.id}:{s.tool}:{result.runs[s.id].status if s.id in result.runs else 'not run'}"
                for s in result.plan
            ],
            "sources": [f"{c.source_type}:{c.source_id}" for c in answer.citations]
            if answer
            else [],
            "sql": [
                str(ev.detail["sql"]) for ev in result.evidence.values() if ev.detail.get("sql")
            ],
            "gaps": len(answer.gaps) if answer else 0,
            "checks": answer.checks if answer else [],
        }
    )


class AuditLog(Protocol):
    async def record(self, entry: AuditRecord) -> None: ...

    async def recent(self, limit: int = 50) -> list[AuditRecord]: ...


class MemoryAuditLog:
    def __init__(self) -> None:
        self.entries: list[AuditRecord] = []

    async def record(self, entry: AuditRecord) -> None:
        self.entries.append(entry)

    async def recent(self, limit: int = 50) -> list[AuditRecord]:
        return list(reversed(self.entries))[:limit]


class PostgresAuditLog:
    """Records in `audit.agent_runs`: key columns for querying, the full record as JSONB."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    async def setup(self) -> None:
        async with await psycopg.AsyncConnection.connect(self.dsn, autocommit=True) as conn:
            await conn.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
            await conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {SCHEMA}.agent_runs (
                    id text PRIMARY KEY,
                    at timestamptz NOT NULL,
                    channel text NOT NULL,
                    user_id text NOT NULL,
                    question text NOT NULL,
                    request_type text,
                    status text NOT NULL,
                    cost_usd double precision NOT NULL,
                    duration_s double precision NOT NULL,
                    record jsonb NOT NULL
                )
                """
            )
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS agent_runs_user_at ON {SCHEMA}.agent_runs "
                "(user_id, at DESC)"
            )

    async def record(self, entry: AuditRecord) -> None:
        try:
            async with await psycopg.AsyncConnection.connect(self.dsn, autocommit=True) as conn:
                await conn.execute(
                    f"INSERT INTO {SCHEMA}.agent_runs (id, at, channel, user_id, question, "
                    "request_type, status, cost_usd, duration_s, record) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        entry.id,
                        entry.at,
                        entry.channel,
                        entry.user_id,
                        entry.question,
                        entry.request_type,
                        entry.status,
                        entry.cost_usd,
                        entry.duration_s,
                        json.dumps(entry.model_dump(mode="json")),
                    ),
                )
        except psycopg.Error:
            logger.exception("Could not write the audit record for %s", entry.user_id)

    async def recent(self, limit: int = 50) -> list[AuditRecord]:
        async with await psycopg.AsyncConnection.connect(self.dsn) as conn:
            cursor = await conn.execute(
                f"SELECT record FROM {SCHEMA}.agent_runs ORDER BY at DESC LIMIT %s", (limit,)
            )
            rows = await cursor.fetchall()
        return [AuditRecord.model_validate(row[0]) for row in rows]
