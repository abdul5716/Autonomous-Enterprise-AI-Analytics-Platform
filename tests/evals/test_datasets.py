from pathlib import Path

import pytest
from pydantic import ValidationError

from analytics_platform.evals.datasets import (
    SUITES,
    AgentItem,
    DocumentItem,
    RoutingItem,
    Suite,
    load,
)


@pytest.mark.parametrize("suite", SUITES)
def test_golden_datasets_load(suite: Suite) -> None:
    items = load(suite)
    assert len(items) >= 8


def test_routing_covers_every_request_type_and_clarification() -> None:
    items = [i for i in load("routing") if isinstance(i, RoutingItem)]
    covered = {t for i in items if len(i.request_type) == 1 for t in i.request_type}
    assert covered == {"data_query", "root_cause", "market_research", "document_qa", "out_of_scope"}
    assert any(i.clarify for i in items)


def test_agent_set_includes_reports_and_access_scoped_users() -> None:
    items = [i for i in load("agent") if isinstance(i, AgentItem)]
    assert any("report" in i.question.lower() for i in items)
    assert any(i.user == "emea.sales" for i in items)


def test_documents_include_access_control_and_unanswerable_items() -> None:
    items = [i for i in load("documents") if isinstance(i, DocumentItem)]
    assert any(i.forbidden_docs for i in items)
    assert any(i.expects_answer is False for i in items)


def test_items_are_validated() -> None:
    with pytest.raises(ValidationError, match="unknown demo user"):
        RoutingItem(id="x", question="q", user="mallory", request_type="data_query")
    with pytest.raises(ValidationError):
        DocumentItem(id="x", question="q", facts=["(unclosed"])
    with pytest.raises(ValidationError):
        RoutingItem.model_validate(
            {"id": "x", "question": "q", "request_type": "data_query", "typo": 1}
        )
    assert RoutingItem(id="x", question="q", request_type="data_query").request_type == [
        "data_query"
    ]


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "routing.yaml").write_text(
        "items:\n"
        "  - {id: a, question: q, request_type: data_query}\n"
        "  - {id: a, question: r, request_type: data_query}\n"
    )
    with pytest.raises(ValueError, match="Duplicate"):
        load("routing", tmp_path)
