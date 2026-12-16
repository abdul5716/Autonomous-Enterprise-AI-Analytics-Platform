"""Run the evaluation suites against the live stack and write evals/results/.

uv run python -m analytics_platform.evals --suite routing
uv run python -m analytics_platform.evals --suite documents --retrieval-only   # no LLM calls
uv run python -m analytics_platform.evals --suite agent --ids e2e-data-01,e2e-doc-01
"""

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence

from analytics_platform.agent.checkpoint import memory_checkpointer
from analytics_platform.agent.graph import build_graph
from analytics_platform.agent.service import AgentService
from analytics_platform.agent.toolbox import Toolbox
from analytics_platform.config import Settings, get_settings
from analytics_platform.evals import report
from analytics_platform.evals.datasets import (
    SUITES,
    AgentItem,
    DocumentItem,
    Item,
    RoutingItem,
    SQLItem,
    Suite,
    load,
)
from analytics_platform.evals.runners import (
    ReferenceWarehouse,
    SuiteResult,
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
from analytics_platform.llm import BaseLLM, build_llm
from analytics_platform.observability.tracing import setup_tracing
from analytics_platform.tools.rag.tool import build_document_tool
from analytics_platform.tools.sql.tool import SQLTool


def _select[I: Item](
    items: Sequence[Item], kind: type[I], ids: set[str], limit: int | None
) -> list[I]:
    chosen = [i for i in items if isinstance(i, kind) and (not ids or i.id in ids)]
    return chosen[:limit] if limit else chosen


async def run(
    suite: Suite, settings: Settings, llm: BaseLLM, args: argparse.Namespace
) -> SuiteResult:
    items = load(suite, args.datasets)
    ids = set(args.ids.split(",")) if args.ids else set()
    if suite == "routing":
        return await run_suite(
            suite,
            _select(items, RoutingItem, ids, args.limit),
            routing_scorer(llm),
            routing_metrics,
            model=settings.llm_fast_model,
            concurrency=args.concurrency,
        )
    if suite == "sql":
        return await run_suite(
            suite,
            _select(items, SQLItem, ids, args.limit),
            sql_scorer(SQLTool(llm, settings), ReferenceWarehouse(settings.duckdb_path)),
            sql_metrics,
            model=settings.llm_strong_model,
            concurrency=args.concurrency,
        )
    if suite == "documents":
        answers = not args.retrieval_only
        return await run_suite(
            suite,
            _select(items, DocumentItem, ids, args.limit),
            document_scorer(build_document_tool(llm, settings), answers=answers),
            document_metrics,
            mode="full" if answers else "retrieval",
            model=settings.llm_strong_model if answers else None,
            concurrency=args.concurrency,
        )
    service = AgentService(build_graph(Toolbox.build(llm, settings), memory_checkpointer()))
    return await run_suite(
        suite,
        _select(items, AgentItem, ids, args.limit),
        agent_scorer(service, None if args.no_rubric else llm),
        agent_metrics,
        model=settings.llm_strong_model,
        concurrency=args.concurrency,
    )


async def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--suite", choices=[*SUITES, "all"], default="all")
    parser.add_argument("--ids", help="comma-separated item ids to run")
    parser.add_argument("--limit", type=int, help="run only the first N items")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="items scored at once (free LLM tiers rate-limit; keep it low)",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="documents suite: score retrieval and access control only (no LLM)",
    )
    parser.add_argument("--no-rubric", action="store_true", help="agent suite: skip the judge")
    parser.add_argument("--datasets", default="evals/datasets")
    parser.add_argument("--out", default="evals/results")
    parser.add_argument("--fail-under", type=float, help="exit 1 if a suite's pass rate is lower")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "LiteLLM", "litellm", "analytics_platform.llm"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = get_settings()
    setup_tracing(settings)
    llm = build_llm(settings)
    suites: list[Suite] = list(SUITES) if args.suite == "all" else [args.suite]
    failed = False
    for suite in suites:
        result = await run(suite, settings, llm, args)
        path = report.save(result, args.out)
        rate = result.metrics.get("pass_rate") or 0.0
        print(
            f"\n{report.result_name(result)}: {result.passed}/{len(result.items)} passed "
            f"({rate:.0%}), {result.llm_calls} LLM calls, {result.duration_s:.0f}s -> {path}"
        )
        for name, value in result.metrics.items():
            print(f"  {name}: {report.fmt(name, value)}")
        failed |= args.fail_under is not None and rate < args.fail_under
    print(f"\nSummary: {args.out}/{report.SUMMARY}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
