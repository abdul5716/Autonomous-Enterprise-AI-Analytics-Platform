from analytics_platform.config import Settings
from analytics_platform.llm import FakeLLM
from analytics_platform.observability.audit import MemoryAuditLog, audit_record
from analytics_platform.security import DEMO_USERS
from tests.agent.conftest import (
    INTENT,
    SYNTHESIS,
    FakeDocs,
    FakeSQL,
    ask,
    draft,
    intent,
    make_toolbox,
)
from tests.agent.test_graph import REFUND

EMEA = DEMO_USERS["emea.sales"]
FINANCE = DEMO_USERS["finance.admin"]


async def test_record_describes_who_asked_what_ran_and_the_outcome(
    agent_settings: Settings,
) -> None:
    llm = (
        FakeLLM()
        .when(INTENT, intent("data_query", goal="Net revenue by region"))
        .when(SYNTHESIS, draft("EMEA fell 28.7% [S1].", {"C1": ["S1"]}))
    )
    result = await ask(make_toolbox(llm, agent_settings, sql=FakeSQL()), "Revenue?", FINANCE)

    record = audit_record(result, user=FINANCE, question="Revenue?", channel="api",
                          duration_s=1.234, job_id="j1")  # fmt: skip

    assert (record.user_id, record.region_scope) == ("finance.admin", None)
    assert record.groups == FINANCE.groups
    assert (record.request_type, record.status, record.channel) == ("data_query", "complete", "api")
    assert record.tools == ["S1:sql:done"]
    assert record.sources == ["sql:sql:rev"]
    assert record.sql == ["SELECT region, SUM(net_revenue) ..."]
    assert result.budget is not None and record.llm_calls == result.budget.llm_calls
    assert record.duration_s == 1.23 and record.job_id == "j1" and record.error is None
    assert record.checks


async def test_document_answer_records_document_sources(agent_settings: Settings) -> None:
    llm = (
        FakeLLM()
        .when(INTENT, intent("document_qa"))
        .when(SYNTHESIS, draft("A 30-day pro-rated refund applies [S1].", {"C1": ["S1"]}))
    )
    toolbox = make_toolbox(llm, agent_settings, documents=FakeDocs(lambda q: REFUND))
    result = await ask(toolbox, "Refund policy?")

    record = audit_record(result, user=FINANCE, question="Refund policy?",
                          channel="cli", duration_s=0.5)  # fmt: skip

    assert record.sources == ["document:DOC-PRC-014"] and record.sql == []


def test_failed_run_is_recorded_with_its_error() -> None:
    record = audit_record(None, user=EMEA, question="Revenue?", channel="api", duration_s=2,
                          error="RuntimeError: boom")  # fmt: skip
    assert record.status == "error" and record.error == "RuntimeError: boom"
    assert record.tools == [] and record.request_type is None


async def test_memory_log_returns_newest_first() -> None:
    log = MemoryAuditLog()
    for question in ("first", "second", "third"):
        await log.record(audit_record(None, user=EMEA, question=question, channel="cli",
                                      duration_s=0))  # fmt: skip
    assert [r.question for r in await log.recent(2)] == ["third", "second"]
