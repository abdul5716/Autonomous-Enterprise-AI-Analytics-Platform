from collections.abc import Iterator

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from analytics_platform.config import Settings
from analytics_platform.llm import FakeLLM
from analytics_platform.observability.tracing import setup_tracing
from analytics_platform.tools.base import ErrorKind, ToolError
from analytics_platform.tools.sql.tool import QueryResult
from tests.agent.conftest import INTENT, SYNTHESIS, FakeSQL, ask, draft, intent, make_toolbox

_exporter = InMemorySpanExporter()


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    """Capture spans in memory; the global tracer provider can only be set once per process."""
    if not isinstance(trace.get_tracer_provider(), TracerProvider):
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(_exporter))
        trace.set_tracer_provider(provider)
    _exporter.clear()
    yield _exporter
    _exporter.clear()


def revenue_llm() -> FakeLLM:
    return (
        FakeLLM()
        .when(INTENT, intent("data_query", goal="Net revenue by region"))
        .when(SYNTHESIS, draft("EMEA fell 28.7% [S1].", {"C1": ["S1"]}))
    )


async def test_each_plan_step_is_a_tool_span(
    agent_settings: Settings, spans: InMemorySpanExporter
) -> None:
    await ask(make_toolbox(revenue_llm(), agent_settings, sql=FakeSQL()), "Revenue by region?")

    (span,) = [s for s in spans.get_finished_spans() if s.name == "S1 sql"]
    attributes = dict(span.attributes or {})
    assert attributes["openinference.span.kind"] == "TOOL"
    assert attributes["tool.name"] == "sql"
    assert attributes["agent.step_status"] == "done" and attributes["agent.attempts"] == 1
    assert "EMEA" in str(attributes["output.value"])
    assert span.status.status_code == trace.StatusCode.OK


async def test_failed_step_span_has_error_status(
    agent_settings: Settings, spans: InMemorySpanExporter
) -> None:
    def refuse(question: str, excluded: frozenset[str]) -> QueryResult:
        raise ToolError("You may not see this data.", kind=ErrorKind.PERMISSION)

    await ask(make_toolbox(revenue_llm(), agent_settings, sql=FakeSQL(refuse)), "Revenue?")

    (span,) = [s for s in spans.get_finished_spans() if s.name == "S1 sql"]
    assert span.status.status_code == trace.StatusCode.ERROR
    assert "may not see" in (span.status.description or "")
    assert dict(span.attributes or {})["agent.step_status"] == "failed"


def test_tracing_is_off_unless_enabled() -> None:
    assert setup_tracing(Settings(_env_file=None, tracing_enabled=False)) is False
