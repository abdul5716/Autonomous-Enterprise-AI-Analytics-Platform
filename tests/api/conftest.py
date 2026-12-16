import json
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from analytics_platform.api.app import create_app
from analytics_platform.config import Settings
from analytics_platform.llm import FakeLLM
from analytics_platform.observability.audit import MemoryAuditLog
from tests.agent.conftest import (
    INTENT,
    SYNTHESIS,
    FakeDocs,
    FakeSQL,
    agent_settings,
    draft,
    intent,
    make_toolbox,
    service,
)
from tests.agent.test_graph import REFUND

__all__ = ["agent_settings"]


@pytest.fixture
def llm() -> FakeLLM:
    def classify(messages: Any) -> str:
        text = str(messages[-1]["content"])
        if "Clarification - Q:" in text or "revenue" in text.lower():
            return json.dumps(intent("data_query", goal="Net revenue by region"))
        if "report" in text.lower():
            return json.dumps(intent("document_qa", "report", goal="Refund policy report"))
        if "performance" in text.lower():
            return json.dumps(intent("data_query", ambiguity="unknown metric",
                                     question="Which metric: revenue or refunds?"))  # fmt: skip
        return json.dumps(intent("document_qa", goal="Enterprise refund policy"))

    report = draft(
        "A 30-day pro-rated refund applies [S1].",
        {"C1": ["S1"]},
        title="Refund policy",
        key_findings=["A 30-day pro-rated refund applies [S1]."],
        sections=[{"heading": "Policy", "paragraphs": ["30-day refunds [S1]."], "evidence": []}],
    )
    return (
        FakeLLM()
        .when(INTENT, classify)
        .when(SYNTHESIS + r".*Refund policy report", report)
        .when(SYNTHESIS + r".*Net revenue", draft("EMEA fell 28.7% [S1].", {"C1": ["S1"]}))
        .when(SYNTHESIS, draft("A 30-day pro-rated refund applies [S1].", {"C1": ["S1"]}))
    )


@pytest.fixture
def audit() -> MemoryAuditLog:
    return MemoryAuditLog()


@pytest.fixture
def http(llm: FakeLLM, agent_settings: Settings, audit: MemoryAuditLog) -> Iterator[TestClient]:
    toolbox = make_toolbox(llm, agent_settings, sql=FakeSQL(), documents=FakeDocs(lambda q: REFUND))
    app = create_app(agent_settings, service=service(toolbox), audit=audit)
    with TestClient(app) as client:
        yield client
