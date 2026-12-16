"""Audit records round-trip through Postgres (schema `audit`)."""

import uuid

import pytest

from analytics_platform.config import Settings
from analytics_platform.observability.audit import PostgresAuditLog, audit_record
from analytics_platform.security import DEMO_USERS

pytestmark = pytest.mark.integration


async def test_records_are_stored_and_listed_newest_first() -> None:
    log = PostgresAuditLog(Settings(_env_file=None).postgres_dsn())
    await log.setup()
    await log.setup()  # idempotent
    marker = uuid.uuid4().hex
    for n in range(2):
        await log.record(audit_record(None, user=DEMO_USERS["emea.sales"],
                                      question=f"{marker} {n}", channel="cli", duration_s=n,
                                      error="test record"))  # fmt: skip

    recent = await log.recent(10)
    mine = [r for r in recent if r.question.startswith(marker)]
    assert [r.question for r in mine] == [f"{marker} 1", f"{marker} 0"]
    assert mine[0].region_scope == ["EMEA"] and mine[0].status == "error"
