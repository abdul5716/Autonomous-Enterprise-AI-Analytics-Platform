"""Eval runners: score each golden item, then aggregate a suite's metrics."""

import asyncio
import html
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
from pydantic import BaseModel, Field

from analytics_platform.agent.graph import classify_intent
from analytics_platform.agent.models import Answer
from analytics_platform.agent.service import AgentService
from analytics_platform.evals.datasets import AgentItem, DocumentItem, RoutingItem, SQLItem
from analytics_platform.evals.metrics import (
    fraction,
    match_results,
    mean,
    pattern_hits,
    retrieval_scores,
)
from analytics_platform.evals.rubric import CRITERIA, grade
from analytics_platform.llm import BaseLLM, LLMError, track_usage
from analytics_platform.security import DEMO_USERS
from analytics_platform.tools.base import ToolError
from analytics_platform.tools.rag.tool import DocumentTool
from analytics_platform.tools.sql.tool import SQLTool

logger = logging.getLogger(__name__)

Score = float | bool | None
RUBRIC_PASS = 3.5


class ItemResult(BaseModel):
    id: str
    passed: bool
    scores: dict[str, Score] = {}
    details: dict[str, Any] = {}
    error: str | None = None


class SuiteResult(BaseModel):
    suite: str
    mode: str = "full"
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    duration_s: float = 0.0
    model: str | None = None
    items: list[ItemResult]
    metrics: dict[str, float | None]
    llm_calls: int = 0
    cached_calls: int = 0
    cost_usd: float = 0.0

    @property
    def passed(self) -> int:
        return sum(i.passed for i in self.items)


def passed(scores: dict[str, Score], required: Sequence[str]) -> bool:
    """Required scores pass when absent (not applicable), True, or a perfect 1.0."""
    return all(scores.get(k) in (None, True) or scores.get(k) == 1.0 for k in required)


def average(results: Sequence[ItemResult], key: str) -> float | None:
    return mean(_number(r.scores.get(key)) for r in results)


def _number(value: Score) -> float | None:
    return None if value is None else float(value)


def failures(results: Sequence[ItemResult], key: str) -> float:
    return float(sum(r.scores.get(key) is False for r in results))


async def run_suite[I](
    suite: str,
    items: Sequence[I],
    score: Callable[[I], Awaitable[ItemResult]],
    aggregate: Callable[[list[ItemResult]], dict[str, float | None]],
    *,
    mode: str = "full",
    concurrency: int = 1,
    model: str | None = None,
) -> SuiteResult:
    """Score items (at most `concurrency` at once); an item that raises fails, the suite goes on."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(item: I) -> ItemResult:
        item_id = str(getattr(item, "id", "?"))
        async with semaphore:
            try:
                result = await score(item)
            except (LLMError, ToolError) as exc:
                result = ItemResult(id=item_id, passed=False, error=f"{type(exc).__name__}: {exc}")
            except Exception as exc:
                logger.exception("Eval item %s crashed", item_id)
                result = ItemResult(id=item_id, passed=False, error=f"{type(exc).__name__}: {exc}")
        logger.info("%s %s %s", suite, item_id, "PASS" if result.passed else "FAIL")
        return result

    started = time.monotonic()
    with track_usage() as usage:
        results = list(await asyncio.gather(*(one(i) for i in items)))
    # Accuracy metrics cover the items that ran; errors (rate limits, outages) are counted apart.
    metrics = aggregate([r for r in results if r.error is None])
    metrics["errors"] = float(sum(r.error is not None for r in results))
    metrics["pass_rate"] = fraction(r.passed for r in results)
    return SuiteResult(
        suite=suite,
        mode=mode,
        duration_s=round(time.monotonic() - started, 1),
        model=model,
        items=results,
        metrics=metrics,
        llm_calls=usage.calls,
        cached_calls=usage.cached_calls,
        cost_usd=round(usage.cost_usd, 6),
    )


# --- routing ---------------------------------------------------------------------------------


def routing_scorer(llm: BaseLLM) -> Callable[[RoutingItem], Awaitable[ItemResult]]:
    async def score(item: RoutingItem) -> ItemResult:
        intent = await classify_intent(llm, item.question, DEMO_USERS[item.user])
        asked = bool(intent.ambiguity and intent.clarifying_question)
        scores: dict[str, Score] = {
            "request_type": intent.request_type in item.request_type,
            "output_format": None
            if item.output_format is None
            else intent.output_format == item.output_format,
            "clarify": asked == item.clarify,
        }
        return ItemResult(
            id=item.id,
            passed=passed(scores, list(scores)),
            scores=scores,
            details={
                "predicted_type": intent.request_type,
                "predicted_format": intent.output_format,
                "clarifying_question": intent.clarifying_question if asked else None,
            },
        )

    return score


def routing_metrics(results: list[ItemResult]) -> dict[str, float | None]:
    return {
        "request_type_accuracy": average(results, "request_type"),
        "output_format_accuracy": average(results, "output_format"),
        "clarification_accuracy": average(results, "clarify"),
    }


# --- text-to-SQL -----------------------------------------------------------------------------


class ReferenceWarehouse:
    """Runs reference SQL read-only on the warehouse, outside the agent's guards."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(self.path, read_only=True, config={"enable_external_access": False})

    def rows(self, sql: str) -> list[tuple[Any, ...]]:
        with self._connect() as con:
            return con.execute(sql).fetchall()

    def aliases(self) -> dict[str, set[str]]:
        """Region codes and names are interchangeable in answers."""
        aliases: dict[str, set[str]] = {}
        for code, name in self.rows("SELECT region_code, region_name FROM dim_region"):
            aliases.setdefault(code.casefold(), set()).add(name.casefold())
            aliases.setdefault(name.casefold(), set()).add(code.casefold())
        return aliases


def sql_scorer(
    tool: SQLTool, reference: ReferenceWarehouse
) -> Callable[[SQLItem], Awaitable[ItemResult]]:
    aliases = reference.aliases()

    async def score(item: SQLItem) -> ItemResult:
        expected = await asyncio.to_thread(reference.rows, item.reference_sql)
        result = await tool.ask(item.question, DEMO_USERS[item.user])
        predicted = [list(row.values()) for row in result.rows]
        match = match_results(expected, predicted, aliases)
        scores: dict[str, Score] = {"exact": match.exact, "row_recall": match.row_recall}
        return ItemResult(
            id=item.id,
            passed=match.exact,
            scores=scores,
            details={
                "method": result.method,
                "source": result.source,
                "sql": result.sql,
                "expected_rows": match.expected,
                "predicted_rows": match.predicted,
                "matched_rows": match.matched,
                "columns": result.columns,
                "preview": result.model_dump(mode="json")["rows"][:5],
            },
        )

    return score


def sql_metrics(results: list[ItemResult]) -> dict[str, float | None]:
    return {
        "execution_accuracy": average(results, "exact"),
        "row_recall": average(results, "row_recall"),
        "semantic_layer_share": fraction(r.details.get("method") == "semantic" for r in results),
    }


# --- documents (RAG) -------------------------------------------------------------------------

DROPPED_CLAIMS = re.compile(r"Dropped (\d+) claim")


def document_scorer(
    tool: DocumentTool, *, answers: bool
) -> Callable[[DocumentItem], Awaitable[ItemResult]]:
    async def score(item: DocumentItem) -> ItemResult:
        user = DEMO_USERS[item.user]
        if item.queries:
            retrieval = await tool.search_many([item.question, *item.queries], user)
        else:
            retrieval = await tool.search(item.question, user)
        docs = list(dict.fromkeys(c.doc_id for c in retrieval.chunks))
        recall, rank = retrieval_scores(docs, item.expect_docs)
        leaked = [d for d in docs if d in item.forbidden_docs]
        superseded = sorted({c.ref for c in retrieval.chunks if c.status != "current"})
        scores: dict[str, Score] = {
            "recall": recall if item.expect_docs else None,
            "reciprocal_rank": rank if item.expect_docs else None,
            "access_ok": not leaked,
            "current_only": not superseded,
        }
        details: dict[str, Any] = {"retrieved_docs": docs, "evidence": retrieval.evidence}
        if leaked:
            details["leaked_docs"] = leaked
        if superseded:
            details["superseded"] = superseded
        required = ["recall", "access_ok", "current_only"]
        if answers:
            required += ["answered", "facts", "must_not"]
            scores_, details_ = await _score_answer(tool, item)
            scores |= scores_
            details |= details_
            scores["access_ok"] = not leaked and not scores_.pop("cited_forbidden")
        return ItemResult(
            id=item.id, passed=passed(scores, required), scores=scores, details=details
        )

    return score


async def _score_answer(
    tool: DocumentTool, item: DocumentItem
) -> tuple[dict[str, Score], dict[str, Any]]:
    queries = [item.question, *item.queries] if item.queries else None
    answer = await tool.ask(item.question, DEMO_USERS[item.user], queries=queries)
    text = " ".join([answer.answer or "", *(c.statement for c in answer.claims)])
    expected = item.expects_answer
    facts = pattern_hits(text, item.facts) if answer.answered else dict.fromkeys(item.facts, False)
    violations = [p for p, hit in pattern_hits(text, item.must_not).items() if hit]
    dropped = sum(int(n) for w in answer.warnings for n in DROPPED_CLAIMS.findall(w))
    claims = len(answer.claims)
    cited_docs = {cid.split("@")[0] for c in answer.claims for cid in c.chunk_ids}
    scores: dict[str, Score] = {
        "answered": None if expected is None else answer.answered == expected,
        "facts": fraction(facts.values()),
        "must_not": not violations if item.must_not else None,
        "faithfulness": claims / (claims + dropped) if claims + dropped else None,
        "citation_precision": fraction(
            any(cid.split("@")[0] in item.expect_docs for cid in c.chunk_ids) for c in answer.claims
        )
        if item.expect_docs
        else None,
        "cited_forbidden": bool(cited_docs & set(item.forbidden_docs)),
    }
    details: dict[str, Any] = {
        "answered": answer.answered,
        "answer": answer.answer,
        "cited_docs": sorted(cited_docs),
        "missed_facts": [p for p, hit in facts.items() if not hit],
    }
    if violations:
        details["must_not_matched"] = violations
    if not answer.answered:
        details["reason"] = answer.reason
    return scores, details


def document_metrics(results: list[ItemResult]) -> dict[str, float | None]:
    metrics = {
        "recall_at_k": average(results, "recall"),
        "mrr": average(results, "reciprocal_rank"),
        "access_violations": failures(results, "access_ok"),
        "superseded_retrieved": failures(results, "current_only"),
    }
    if any("answered" in r.scores for r in results):
        metrics |= {
            "answer_accuracy": average(results, "answered"),
            "fact_recall": average(results, "facts"),
            "must_not_violations": failures(results, "must_not"),
            "faithfulness": average(results, "faithfulness"),
            "citation_precision": average(results, "citation_precision"),
        }
    return metrics


# --- end-to-end agent ------------------------------------------------------------------------

TAGS = re.compile(r"<[^>]+>")


def answer_text(answer: Answer) -> str:
    """Everything a reader sees: the text, key findings, tables and the report's HTML text."""
    parts = [answer.text, *answer.key_findings]
    for table in [*answer.tables, *(c.data for c in answer.charts)]:
        parts.append(table.title)
        parts.extend(" ".join(str(v) for v in row) for row in table.rows)
    if answer.report and Path(answer.report.html).is_file():
        parts.append(html.unescape(TAGS.sub(" ", Path(answer.report.html).read_text())))
    return "\n".join(parts)


def _source_found(prefix: str, answer: Answer) -> bool:
    if prefix == "sql":
        return any(c.source_type == "sql" for c in answer.citations)
    return any(c.source_id.startswith(prefix) for c in answer.citations)


def agent_scorer(
    service: AgentService, judge: BaseLLM | None
) -> Callable[[AgentItem], Awaitable[ItemResult]]:
    async def score(item: AgentItem) -> ItemResult:
        user = DEMO_USERS[item.user]
        started = time.monotonic()
        result = await service.ask(item.question, user)
        asked = result.clarifying_question if result.status == "needs_clarification" else None
        if asked and item.clarify_reply:
            result = await service.clarify(result.thread_id, item.clarify_reply)
        duration = round(time.monotonic() - started, 1)
        details: dict[str, Any] = {
            "request_type": result.intent.request_type if result.intent else None,
            "clarifying_question": asked,
            "duration_s": duration,
            "llm_calls": result.budget.llm_calls if result.budget else None,
            "cost_usd": result.budget.cost_usd if result.budget else None,
        }
        answer = result.answer
        if answer is None:
            details["status"] = result.status
            return ItemResult(id=item.id, passed=False, scores={"status": False}, details=details)

        text = answer_text(answer)
        facts = pattern_hits(text, item.facts)
        violations = [p for p, hit in pattern_hits(text, item.must_not).items() if hit]
        sources = {p: _source_found(p, answer) for p in item.expect_sources}
        scores: dict[str, Score] = {
            "request_type": result.intent is not None
            and result.intent.request_type in item.request_type,
            "status": answer.status in item.status,
            "facts": fraction(facts.values()),
            "must_not": not violations if item.must_not else None,
            "sources": fraction(sources.values()),
            "citations": len(answer.citations) >= item.min_citations,
        }
        details |= {
            "status": answer.status,
            "confidence": answer.confidence,
            "citations": [f"{c.source_type}:{c.source_id}" for c in answer.citations],
            "missed_facts": [p for p, hit in facts.items() if not hit],
            "missed_sources": [p for p, hit in sources.items() if not hit],
            "gaps": answer.gaps,
        }
        if violations:
            details["must_not_matched"] = violations
        if item.rubric and judge is not None and answer.status != "refused":
            rubric = await grade(
                judge,
                item.question,
                text[:12000],
                details["citations"],
                reference=_reference(item),
            )
            for criterion in CRITERIA:
                scores[f"rubric_{criterion}"] = float(getattr(rubric, criterion))
            scores["rubric_mean"] = rubric.mean
            details["rubric_rationale"] = rubric.rationale
        ok = passed(scores, ["request_type", "status", "facts", "must_not", "sources", "citations"])
        rubric_mean = _number(scores.get("rubric_mean"))
        rubric_ok = rubric_mean is None or rubric_mean >= RUBRIC_PASS
        return ItemResult(id=item.id, passed=ok and rubric_ok, scores=scores, details=details)

    return score


def _reference(item: AgentItem) -> str:
    parts = [item.notes] if item.notes else []
    if item.facts:
        parts.append("mentions " + ", ".join(f"/{p}/" for p in item.facts))
    if item.expect_sources:
        parts.append("draws on " + ", ".join(item.expect_sources))
    return "; ".join(parts)


def agent_metrics(results: list[ItemResult]) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {
        "request_type_accuracy": average(results, "request_type"),
        "status_accuracy": average(results, "status"),
        "fact_recall": average(results, "facts"),
        "source_recall": average(results, "sources"),
        "must_not_violations": failures(results, "must_not"),
    }
    for criterion in (*CRITERIA, "mean"):
        metrics[f"rubric_{criterion}"] = average(results, f"rubric_{criterion}")
    metrics["mean_duration_s"] = mean(r.details.get("duration_s") for r in results)
    metrics["mean_llm_calls"] = mean(r.details.get("llm_calls") for r in results)
    return metrics
