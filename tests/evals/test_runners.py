import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, cast

import duckdb
import pytest

from analytics_platform.config import Settings
from analytics_platform.evals import report
from analytics_platform.evals.datasets import AgentItem, DocumentItem, RoutingItem, SQLItem
from analytics_platform.evals.runners import (
    ReferenceWarehouse,
    agent_metrics,
    agent_scorer,
    document_metrics,
    document_scorer,
    routing_metrics,
    routing_scorer,
    run_suite,
    sql_metrics,
    sql_scorer,
)
from analytics_platform.llm import FakeLLM
from analytics_platform.security import UserContext
from analytics_platform.tools.base import ErrorKind, ToolError
from analytics_platform.tools.rag.models import RetrievedChunk
from analytics_platform.tools.rag.retrieval import Retrieval
from analytics_platform.tools.rag.tool import Claim, DocumentAnswer, DocumentTool
from analytics_platform.tools.sql.tool import QueryResult, SQLTool
from tests.agent.conftest import (
    INTENT,
    SQL_CITATION,
    SYNTHESIS,
    FakeDocs,
    draft,
    intent,
    make_toolbox,
    service,
)
from tests.agent.test_graph import REFUND

RUBRIC = r"You grade answers from the analytics assistant"


# --- routing ---------------------------------------------------------------------------------


async def test_routing_scores_type_format_and_clarification() -> None:
    def classify(messages: Any) -> str:
        text = str(messages[-1]["content"])
        if "performing" in text:
            return json.dumps(intent("data_query", ambiguity="metric", question="Which metric?"))
        if "chart" in text:
            return json.dumps(intent("data_query", "table"))  # wrong format
        return json.dumps(intent("document_qa"))

    items = [
        RoutingItem(id="doc", question="Refund policy?", request_type="document_qa"),
        RoutingItem(id="chart", question="Revenue chart", request_type="data_query",
                    output_format="chart"),
        RoutingItem(id="vague", question="How are we performing?",
                    request_type=["data_query", "root_cause"], clarify=True),
        RoutingItem(id="false-alarm", question="Refunds by reason", request_type="data_query"),
    ]  # fmt: skip
    llm = FakeLLM().when(INTENT, classify)

    result = await run_suite("routing", items, routing_scorer(llm), routing_metrics)

    assert {i.id: i.passed for i in result.items} == {
        "doc": True, "chart": False, "vague": True, "false-alarm": False,
    }  # fmt: skip
    assert result.metrics["request_type_accuracy"] == 0.75
    assert result.metrics["output_format_accuracy"] == 0.0
    assert result.metrics["clarification_accuracy"] == 1.0
    assert result.metrics["pass_rate"] == 0.5
    assert result.llm_calls == 4


# --- SQL -------------------------------------------------------------------------------------


@pytest.fixture
def warehouse(tmp_path: Path) -> ReferenceWarehouse:
    path = tmp_path / "wh.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE dim_region (region_code TEXT, region_name TEXT)")
        con.execute("INSERT INTO dim_region VALUES ('EMEA', 'Europe, Middle East and Africa'), "
                    "('APAC', 'Asia Pacific')")  # fmt: skip
        con.execute("CREATE TABLE sales (region_code TEXT, amount DOUBLE)")
        con.execute("INSERT INTO sales VALUES ('EMEA', 10.5), ('APAC', 4.25), ('EMEA', 1.0)")
    return ReferenceWarehouse(path)


@dataclass
class ScriptedSQL:
    answers: dict[str, list[dict[str, Any]] | Exception]
    method: str = "semantic"

    async def ask(self, question: str, user: UserContext, **_: Any) -> QueryResult:
        answer = self.answers[question]
        if isinstance(answer, Exception):
            raise answer
        return QueryResult(
            method="semantic" if self.method == "semantic" else "sql",
            source="warehouse",
            sql="SELECT ...",
            columns=list(answer[0]) if answer else [],
            rows=answer,
            citation=SQL_CITATION,
        )


async def test_sql_execution_accuracy(warehouse: ReferenceWarehouse) -> None:
    by_region = "SELECT region_code, SUM(amount) FROM sales GROUP BY 1"
    items = [
        SQLItem(id="right", question="by region", reference_sql=by_region),
        SQLItem(id="missing-row", question="by region, wrong", reference_sql=by_region),
        SQLItem(id="refused", question="drop it", reference_sql=by_region),
    ]
    tool = ScriptedSQL({
        "by region": [
            {"region": "Asia Pacific", "net": 4.25, "previous": 3.0},
            {"region": "Europe, Middle East and Africa", "net": 11.5, "previous": 9.0},
        ],
        "by region, wrong": [{"region": "EMEA", "net": 11.5}],
        "drop it": ToolError("Only read-only queries are allowed.", kind=ErrorKind.PERMISSION),
    })  # fmt: skip

    result = await run_suite("sql", items, sql_scorer(cast(SQLTool, tool), warehouse), sql_metrics)

    by_id = {i.id: i for i in result.items}
    assert by_id["right"].passed and by_id["right"].details["method"] == "semantic"
    assert not by_id["missing-row"].passed and by_id["missing-row"].scores["row_recall"] == 0.5
    assert by_id["refused"].error is not None and "read-only" in by_id["refused"].error
    # Accuracy covers the two items that ran; the refusal is counted as an error, and a failure.
    assert result.metrics["execution_accuracy"] == 0.5
    assert result.metrics["row_recall"] == 0.75
    assert result.metrics["errors"] == 1.0
    assert result.metrics["pass_rate"] == pytest.approx(1 / 3)


# --- documents -------------------------------------------------------------------------------


def chunk(
    doc_id: str, n: int = 0, *, status: str = "current", score: float = 0.9
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{doc_id}@1.0#{n}", doc_id=doc_id, version="1.0", title=doc_id,
        doc_type="policy", status=status, effective_date=date(2026, 1, 1), supersedes=None,
        section="Refunds", page=1, content="Enterprise: pro-rated refund within 30 days.",
        score=score,
    )  # fmt: skip


@dataclass
class ScriptedDocs:
    chunks: list[RetrievedChunk]
    answer: str | None = "Enterprise customers get a pro-rated refund within 30 days."
    claims: list[Claim] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    searched: list[list[str]] = field(default_factory=list)

    def retrieval(self, query: str) -> Retrieval:
        return Retrieval(query=query, chunks=self.chunks, evidence="strong")

    async def search(self, query: str, user: UserContext, **_: Any) -> Retrieval:
        self.searched.append([query])
        return self.retrieval(query)

    async def search_many(self, queries: list[str], user: UserContext, **_: Any) -> Retrieval:
        self.searched.append(queries)
        return self.retrieval(" | ".join(queries))

    async def ask(self, question: str, user: UserContext, **_: Any) -> DocumentAnswer:
        return DocumentAnswer(
            question=question,
            answered=self.answer is not None,
            answer=self.answer,
            claims=self.claims,
            citations=[],
            retrieval=self.retrieval(question),
            warnings=self.warnings,
        )


def claim(doc_id: str) -> Claim:
    return Claim(statement="Pro-rated refund.", chunk_ids=[f"{doc_id}@1.0#0"], quote="pro-rated")


async def test_retrieval_checks_recall_access_and_superseded_versions() -> None:
    tool = ScriptedDocs([chunk("POL-OPS-003"), chunk("POL-FIN-007", status="superseded"),
                         chunk("MEMO-PRC-2026-04")])  # fmt: skip
    items = [
        DocumentItem(id="found", question="SLA?", expect_docs=["POL-OPS-003", "POL-SEC-002"]),
        DocumentItem(id="leak", question="Pricing?", user="employee",
                     forbidden_docs=["MEMO-PRC-2026-04"], queries=["price change", "EMEA"]),
    ]  # fmt: skip

    result = await run_suite(
        "documents", items, document_scorer(cast(DocumentTool, tool), answers=False),
        document_metrics, mode="retrieval",
    )  # fmt: skip

    found, leak = result.items
    assert found.scores["recall"] == 0.5 and found.scores["reciprocal_rank"] == 1.0
    assert found.scores["current_only"] is False and not found.passed
    assert leak.details["leaked_docs"] == ["MEMO-PRC-2026-04"] and not leak.passed
    assert tool.searched[1] == ["Pricing?", "price change", "EMEA"]
    assert result.metrics["access_violations"] == 1.0
    assert result.metrics["superseded_retrieved"] == 2.0
    assert "fact_recall" not in result.metrics


async def test_answers_check_facts_superseded_figures_and_faithfulness() -> None:
    tool = ScriptedDocs(
        [chunk("POL-FIN-007")],
        answer="A pro-rated refund within 30 days; above $25,000 the CFO approves.",
        claims=[claim("POL-FIN-007"), claim("POL-SEC-002")],
        warnings=["Dropped 2 claim(s) whose quotes could not be verified."],
    )
    item = DocumentItem(
        id="refund", question="Refund policy?", expect_docs=["POL-FIN-007"],
        facts=[r"30\s*days", r"VP of Finance"], must_not=[r"\$25,000"],
    )  # fmt: skip

    result = await run_suite(
        "documents", [item], document_scorer(cast(DocumentTool, tool), answers=True),
        document_metrics,
    )  # fmt: skip

    scores = result.items[0].scores
    assert scores["facts"] == 0.5 and scores["must_not"] is False
    assert scores["faithfulness"] == 0.5  # 2 kept, 2 dropped
    assert scores["citation_precision"] == 0.5
    assert scores["answered"] is True and not result.items[0].passed
    assert result.items[0].details["must_not_matched"] == [r"\$25,000"]
    assert result.metrics["must_not_violations"] == 1.0


async def test_unanswerable_question_passes_when_the_tool_declines() -> None:
    tool = ScriptedDocs([], answer=None)
    item = DocumentItem(id="leave", question="Parental leave?", answerable=False)
    result = await run_suite(
        "documents", [item], document_scorer(cast(DocumentTool, tool), answers=True),
        document_metrics,
    )  # fmt: skip
    assert result.items[0].passed and result.metrics["answer_accuracy"] == 1.0


# --- end-to-end agent ------------------------------------------------------------------------


def grade(accuracy: int = 5, clarity: int = 4) -> dict[str, Any]:
    return {"accuracy": accuracy, "completeness": 4, "citations": 5, "clarity": clarity,
            "rationale": "Accurate and cited."}  # fmt: skip


async def test_agent_items_score_status_facts_sources_and_rubric(
    agent_settings: Settings,
) -> None:
    llm = (
        FakeLLM()
        .when(INTENT, intent("document_qa", goal="Enterprise refund policy"))
        .when(SYNTHESIS, draft("A 30-day pro-rated refund applies [S1].", {"C1": ["S1"]}))
        .when(RUBRIC, grade())
    )
    agent = service(make_toolbox(llm, agent_settings, documents=FakeDocs(lambda q: REFUND)))
    items = [
        AgentItem(id="good", question="Refund policy?", request_type="document_qa",
                  status=["complete"], facts=["30-day"], expect_sources=["DOC-PRC-014"],
                  min_citations=1, rubric=True),
        AgentItem(id="bad", question="Refund policy again?", request_type="data_query",
                  status=["complete"], facts=["VP of Finance"], must_not=["pro-rated"],
                  expect_sources=["sql"]),
    ]  # fmt: skip

    result = await run_suite("agent", items, agent_scorer(agent, llm), agent_metrics)

    good, bad = result.items
    assert good.passed, good
    assert good.scores["rubric_mean"] == 4.5 and good.details["citations"] == [
        "document:DOC-PRC-014"
    ]
    assert not bad.passed
    assert bad.scores["request_type"] is False and bad.scores["facts"] == 0.0
    assert bad.details["missed_sources"] == ["sql"] and "rubric_mean" not in bad.scores
    assert result.metrics["rubric_accuracy"] == 5.0
    assert result.metrics["must_not_violations"] == 1.0
    assert result.metrics["mean_llm_calls"] is not None


async def test_low_rubric_grade_fails_an_otherwise_correct_answer(
    agent_settings: Settings,
) -> None:
    llm = (
        FakeLLM()
        .when(INTENT, intent("document_qa"))
        .when(SYNTHESIS, draft("A 30-day pro-rated refund applies [S1].", {"C1": ["S1"]}))
        .when(RUBRIC, grade(accuracy=2, clarity=2))
    )
    agent = service(make_toolbox(llm, agent_settings, documents=FakeDocs(lambda q: REFUND)))
    item = AgentItem(id="x", question="Refund policy?", request_type="document_qa",
                     status=["complete"], rubric=True)  # fmt: skip

    result = await run_suite("agent", [item], agent_scorer(agent, llm), agent_metrics)

    assert result.items[0].scores["rubric_mean"] == 3.25 and not result.items[0].passed


# --- report ----------------------------------------------------------------------------------


async def test_results_are_saved_and_summarised(tmp_path: Path) -> None:
    llm = FakeLLM().when(INTENT, intent("document_qa"))
    items = [
        RoutingItem(id="ok", question="Refund policy?", request_type="document_qa"),
        RoutingItem(id="wrong", question="Revenue?", request_type="data_query"),
    ]
    routing = await run_suite(
        "routing", items, routing_scorer(llm), routing_metrics, model="free-model"
    )
    retrieval = await run_suite(
        "documents", [DocumentItem(id="d", question="q", expect_docs=["POL-OPS-003"])],
        document_scorer(cast(DocumentTool, ScriptedDocs([chunk("POL-OPS-003")])), answers=False),
        document_metrics, mode="retrieval",
    )  # fmt: skip

    report.save(routing, tmp_path)
    path = report.save(retrieval, tmp_path)

    assert path.name == "documents-retrieval.json"
    assert [r.suite for r in report.load_all(tmp_path)] == ["routing", "documents"]
    summary = (tmp_path / report.SUMMARY).read_text()
    assert "| routing | full | 2 | 1 (50%) | free-model |" in summary
    assert "| request_type_accuracy | 50% |" in summary
    assert "| recall_at_k | 100% |" in summary
    assert "- `wrong`: request_type" in summary
