"""OpenTelemetry tracing to Arize Phoenix.

LangGraph nodes and LiteLLM calls are traced by OpenInference instrumentors; each plan step gets
its own TOOL span. With tracing disabled the spans are no-ops.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry import trace

from analytics_platform.config import Settings

logger = logging.getLogger(__name__)
tracer = trace.get_tracer("analytics_platform.agent")
_enabled = False
MAX_ATTRIBUTE_CHARS = 4000


def setup_tracing(settings: Settings) -> bool:
    """Send traces to Phoenix if enabled; safe to call more than once."""
    global _enabled
    if _enabled or not settings.tracing_enabled:
        return _enabled
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from openinference.instrumentation.litellm import LiteLLMInstrumentor
    from phoenix.otel import register

    provider = register(
        endpoint=f"{settings.phoenix_url.rstrip('/')}/v1/traces",
        project_name=settings.phoenix_project,
        api_key=settings.phoenix_api_key.get_secret_value() if settings.phoenix_api_key else None,
        protocol="http/protobuf",
        batch=True,
        verbose=False,
    )
    LangChainInstrumentor().instrument(tracer_provider=provider)
    LiteLLMInstrumentor().instrument(tracer_provider=provider)  # type: ignore[no-untyped-call]
    _enabled = True
    logger.info("Tracing to Phoenix at %s (project %s)", settings.phoenix_url,
                settings.phoenix_project)  # fmt: skip
    return True


def _clip(text: str) -> str:
    return text if len(text) <= MAX_ATTRIBUTE_CHARS else text[:MAX_ATTRIBUTE_CHARS] + "…"


@contextmanager
def tool_span(step_id: str, tool: str, tool_input: str) -> Iterator[trace.Span]:
    """A TOOL span for one plan step, nested under the executor node's span."""
    attributes: dict[str, Any] = {
        SpanAttributes.OPENINFERENCE_SPAN_KIND: OpenInferenceSpanKindValues.TOOL.value,
        SpanAttributes.TOOL_NAME: tool,
        SpanAttributes.INPUT_VALUE: _clip(tool_input),
        "agent.step_id": step_id,
    }
    with tracer.start_as_current_span(f"{step_id} {tool}", attributes=attributes) as span:
        yield span


def end_tool_span(
    span: trace.Span, *, status: str, attempts: int, output: str, error: str | None
) -> None:
    span.set_attribute(SpanAttributes.OUTPUT_VALUE, _clip(output))
    span.set_attribute("agent.step_status", status)
    span.set_attribute("agent.attempts", attempts)
    if error:
        span.set_status(trace.Status(trace.StatusCode.ERROR, _clip(error)))
    else:
        span.set_status(trace.Status(trace.StatusCode.OK))
