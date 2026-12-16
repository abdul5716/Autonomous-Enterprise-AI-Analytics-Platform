import json
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

from analytics_platform.agent.models import (
    ContractItem,
    DraftAnswer,
    Evidence,
    EvidenceClaim,
    Issue,
    PlanStep,
    TableData,
)
from analytics_platform.agent.pii import redact_table, redact_text
from analytics_platform.agent.planning import append_steps
from analytics_platform.agent.validation import (
    check_draft,
    figures,
    judge_completion,
    strip_statements,
    validate_evidence,
)
from analytics_platform.config import Settings
from analytics_platform.llm import FakeLLM, Message
from analytics_platform.security import DEMO_USERS
from analytics_platform.tools.rag.tool import Claim
from analytics_platform.tools.sql.tool import QueryResult
from tests.agent.conftest import (
    FINANCE,
    INTENT,
    JUDGE,
    OUTAGE_DOC,
    PLANNER,
    PRICING_DOC,
    REVISION,
    SQL_CITATION,
    SUPPLEMENT,
    SYNTHESIS,
    WEB_SOURCE,
    FakeDocs,
    FakeSQL,
    FakeWeb,
    ask,
    draft,
    intent,
    make_toolbox,
    no_doc_answer,
)
from tests.agent.test_graph import REFUND, plan, step

REVENUE = TableData(
    columns=["region", "net_revenue", "net_revenue_change", "net_revenue_change_pct"],
    rows=[
        ["EMEA", 10_730_000.0, -4_324_000.0, -28.71],
        ["APAC", 4_270_000.0, -2_200_000.0, -33.99],
    ],
    title="Net revenue by region",
)
SQL_EVIDENCE = Evidence(
    step_id="S1", tool="sql", found=True, summary="Net revenue", table=REVENUE,
    citations=[SQL_CITATION],
)  # fmt: skip
DOC_EVIDENCE = Evidence(
    step_id="S2",
    tool="documents",
    found=True,
    summary="- [S2.1] Professional prices rose 15% on 1 July.\n- [S2.2] A 9-hour outage hit APAC.",
    citations=[PRICING_DOC, OUTAGE_DOC],
    claims=[
        EvidenceClaim(id="S2.1", statement="Prices rose 15%", citations=[PRICING_DOC]),
        EvidenceClaim(id="S2.2", statement="APAC outage", citations=[OUTAGE_DOC]),
    ],
)
EVIDENCE = {"S1": SQL_EVIDENCE, "S2": DOC_EVIDENCE}


def make_draft(answer: str, **extra: Any) -> DraftAnswer:
    return DraftAnswer.model_validate(draft(answer, {"C1": ["S1"]}, **extra))


# --- figures -------------------------------------------------------------------------------------


def test_figures_skip_years_dates_counts_and_citations() -> None:
    text = (
        "In 2026 Q3 (1 July to 30 September, see 2026-07-10) EMEA fell $4.32M or -28.7% "
        "across 4 regions [S1][2], from 10,730,000 to about $10.7 million."
    )
    assert [f.raw for f in figures(text)] == ["$4.32M", "28.7%", "10,730,000", "$10.7 million"]


def test_rounded_figures_match_the_evidence_and_invented_ones_do_not() -> None:
    ok = make_draft(
        "EMEA fell $4.32M (-28.7%) [S1], about $4.3 million [S1]. Prices rose 15% [S2.1]. "
        "APAC fell 34% [S1]. EMEA revenue was 10,730,000 [S1]."
    )
    assert check_draft(ok, EVIDENCE).issues == []
    assert check_draft(ok, EVIDENCE).numbers_checked == 6

    bad = make_draft("EMEA fell $5.1M [S1]. Prices rose 15%.")
    issues = check_draft(bad, EVIDENCE).issues
    assert [(i.check, i.severity, i.text) for i in issues] == [
        ("numbers", "major", "EMEA fell $5.1M [S1]."),
        ("citations", "minor", "Prices rose 15%."),
    ]


def test_figures_from_the_question_count_as_evidence_and_unknown_refs_are_reported() -> None:
    result = check_draft(
        make_draft("You asked about a 40% target [S9]."), EVIDENCE, ["Did we hit 40%?"]
    )
    assert [i.message for i in result.issues] == ["cites S9, which is not evidence that was found"]


# --- personal data and step checks ---------------------------------------------------------------


def test_redaction_removes_contact_details_but_not_figures_or_dates() -> None:
    text = (
        "Call +44 20 7946 0958 or mail anna.lee@nimbus.example; card 4111 1111 1111 1111. "
        "Revenue 4,324,000 on 2026-07-10, invoice 1234 5678 9012 3456."
    )
    clean, kinds = redact_text(text)
    assert kinds == {"phone number", "email address", "card number"}
    assert "4,324,000 on 2026-07-10" in clean
    assert "1234 5678 9012 3456" in clean  # fails the Luhn check, so not a card number
    table, found = redact_table(
        TableData(columns=["rep", "email"], rows=[["Anna Lee", "anna@x.example"]], title="Reps")
    )
    assert table.rows == [["Anna Lee", "[removed]"]] and found == {"email address"}


def test_step_results_outside_the_users_region_are_rejected() -> None:
    emea = DEMO_USERS["emea.sales"]
    _, problems = validate_evidence(SQL_EVIDENCE, emea)
    assert problems == ["it returned rows for regions outside your access (APAC)"]
    assert validate_evidence(SQL_EVIDENCE, FINANCE)[1] == []

    unquoted = DOC_EVIDENCE.model_copy(update={"claims": []})
    assert validate_evidence(unquoted, FINANCE)[1] == [
        "the answer has no quoted support from its sources"
    ]


# --- degrading and completion --------------------------------------------------------------------


def test_unfixed_statements_are_removed_from_every_part_of_the_draft() -> None:
    d = make_draft(
        "EMEA fell 28.7% [S1].\n\n- Prices rose 15% [S2.1].\n- A rival caused it [S2.2].",
        key_findings=["A rival caused it [S2.2].", "EMEA fell 28.7% [S1]."],
    )
    issue = Issue(
        check="grounding", severity="major", message="x", text="A rival caused it [S2.2]."
    )
    stripped, removed = strip_statements(d, [issue])
    assert stripped.answer == "EMEA fell 28.7% [S1].\n\n- Prices rose 15% [S2.1]."
    assert stripped.key_findings == ["EMEA fell 28.7% [S1]."]
    assert removed == ["A rival caused it."]


def test_completion_needs_cited_or_displayed_evidence() -> None:
    contract = [
        ContractItem(id="C1", description="Change"),
        ContractItem(id="C2", description="Why"),
    ]
    steps = [
        PlanStep(id="S1", tool="sql", input="q", covers=["C1"]),
        PlanStep(id="S2", tool="documents", input="q", covers=["C2"]),
    ]
    uncited = make_draft("EMEA fell 28.7%.")
    statuses = judge_completion(contract, steps, EVIDENCE, uncited)
    assert [(s.met, s.reason) for s in statuses] == [
        (True, None),  # the sql table is shown with the answer
        (False, "the evidence found was not used in the answer"),
    ]
    cited = make_draft("Prices rose 15% [S2.1].")
    assert all(s.met for s in judge_completion(contract, steps, EVIDENCE, cited))
    missing = judge_completion(contract, steps, {"S1": SQL_EVIDENCE}, cited)
    assert missing[1].reason == "no step found evidence for it"


def test_supplementary_steps_are_renumbered_and_repeats_dropped() -> None:
    existing = [PlanStep(id="S1", tool="sql", input="Revenue"), PlanStep(id="S2", tool="web",
                input="x")]  # fmt: skip
    new = [
        PlanStep(id="S1", tool="sql", input="revenue "),
        PlanStep(id="S2", tool="documents", input="Why", depends_on=["S1"]),
        PlanStep(id="S3", tool="chart", input="", depends_on=["S2", "S1"]),
    ]
    steps = append_steps(existing, new)
    assert [(s.id, s.tool, s.depends_on) for s in steps[2:]] == [
        ("S3", "documents", ["S1"]),
        ("S4", "chart", ["S3", "S1"]),
    ]


# --- the graph -----------------------------------------------------------------------------------


async def test_invented_figure_is_sent_back_and_fixed(agent_settings: Settings) -> None:
    llm = (
        FakeLLM()
        .when(INTENT, intent("document_qa", goal="Enterprise refund policy"))
        .when(REVISION, draft("A 30-day pro-rated refund applies [S1].", {"C1": ["S1"]}))
        .when(SYNTHESIS, draft("Refunds are pro-rated over 45 days [S1].", {"C1": ["S1"]}))
    )
    result = await ask(make_toolbox(llm, agent_settings, documents=FakeDocs(lambda q: REFUND)),
                       "What is the refund policy?")  # fmt: skip

    answer = result.answer
    assert answer is not None and answer.status == "complete"
    assert answer.text == "A 30-day pro-rated refund applies [1]."
    assert result.budget is not None and result.budget.revisions == 1
    revision = next(c for c in llm.calls if "A reviewer found" in str(c.messages))
    assert "45 does not appear in the evidence" in str(revision.messages)
    assert "Rewritten 1 time(s) to fix problems found in review." in answer.checks


async def test_figure_still_wrong_after_revision_is_removed(agent_settings: Settings) -> None:
    text = "Refunds take 45 days [S1]. A 30-day pro-rated refund applies [S1]."
    llm = (
        FakeLLM()
        .when(INTENT, intent("document_qa", goal="Enterprise refund policy"))
        .when(SYNTHESIS, draft(text, {"C1": ["S1"]}))
    )
    result = await ask(make_toolbox(llm, agent_settings, documents=FakeDocs(lambda q: REFUND)),
                       "What is the refund policy?")  # fmt: skip

    answer = result.answer
    assert answer is not None and answer.status == "complete"
    assert answer.text == "A 30-day pro-rated refund applies [1]."
    assert 'Removed a statement the evidence does not support: "Refunds take 45 days."' in (
        answer.warnings
    )
    assert answer.confidence == "medium"
    assert "1 unsupported statement(s) removed." in answer.checks


async def test_judge_catches_a_speculative_cause(agent_settings: Settings) -> None:
    speculative = "APAC fell 33.99% [S1] because a competitor ran a 40% discount [S2.1]."
    fixed = "APAC fell 33.99% [S1]. A competitor ran a 40% discount at the same time [S2.1]."
    verdicts = iter(
        [
            {"problems": [{"statement": "APAC fell 33.99% because a competitor ran a 40% "
                           "discount.", "problem": "the source does not link the discount to "
                           "the decline", "severity": "major"}]},
            {"problems": []},
        ]
    )  # fmt: skip

    def judge(messages: Sequence[Message]) -> str:
        return json.dumps(next(verdicts))

    llm = (
        FakeLLM()
        .when(INTENT, intent("market_research", goal="APAC versus competitors"))
        .when(PLANNER, plan(step("S1", "sql", "APAC revenue", covers=["C1"]),
                            step("S2", "web", "competitor promotions APAC", covers=["C1"])))
        .when(JUDGE, judge)
        .when(REVISION, draft(fixed, {"C1": ["S1", "S2"]}))
        .when(SYNTHESIS, draft(speculative, {"C1": ["S1", "S2"]}))
    )  # fmt: skip
    result = await ask(make_toolbox(llm, agent_settings, sql=FakeSQL(), web=FakeWeb()), "APAC?")

    answer = result.answer
    assert answer is not None and answer.status == "complete"
    assert "at the same time" in answer.text
    assert "An independent review found no unsupported statements." in answer.checks
    assert any(e.node == "validate" and "[grounding]" in e.message for e in result.trace)


async def test_claim_ids_cite_only_their_own_document(agent_settings: Settings) -> None:
    two_docs = SimpleNamespace(
        answered=True,
        answer="Prices rose and APAC had an outage.",
        claims=[
            Claim(statement="Prices rose 15%", chunk_ids=["DOC-PRC-014@1#0"], quote="15%"),
            Claim(statement="APAC outage on 10 July", chunk_ids=["DOC-INC-031@1#2"], quote="out"),
        ],
        citations=[PRICING_DOC, OUTAGE_DOC],
        warnings=[],
        reason=None,
        retrieval=SimpleNamespace(evidence="strong"),
    )
    llm = (
        FakeLLM()
        .when(INTENT, intent("document_qa", goal="What happened in APAC?"))
        .when(SYNTHESIS, draft("APAC had an outage on 10 July [S1.2].", {"C1": ["S1"]}))
    )
    result = await ask(
        make_toolbox(llm, agent_settings, documents=FakeDocs(lambda q: two_docs)), "APAC?"
    )
    assert result.answer is not None
    assert result.answer.citations == [OUTAGE_DOC]
    synthesis = next(c for c in llm.calls if "You write the final answer" in str(c.messages))
    assert "[S1.1] Prices rose 15%" in str(synthesis.messages)


async def test_personal_details_never_reach_the_model_or_the_user(
    agent_settings: Settings,
) -> None:
    reps = QueryResult(
        method="sql",
        source="crm",
        question="reps",
        sql="SELECT full_name, email FROM sales_reps",
        columns=["full_name", "email"],
        rows=[{"full_name": "Anna Lee", "email": "anna.lee@nimbus-analytics.example"}],
        citation=SQL_CITATION,
    )
    llm = (
        FakeLLM()
        .when(INTENT, intent("data_query", "table", goal="Sales reps"))
        .when(SYNTHESIS, draft("Anna Lee (anna.lee@nimbus-analytics.example) [S1].",
                               {"C1": ["S1"]}))
    )  # fmt: skip
    sql = FakeSQL(handler=lambda q, excluded: reps)
    result = await ask(make_toolbox(llm, agent_settings, sql=sql), "List sales reps")

    answer = result.answer
    assert answer is not None
    assert "@" not in answer.text and answer.tables[0].rows == [["Anna Lee", "[removed]"]]
    assert "Personal details (email address) were removed from the results." in answer.warnings
    synthesis = next(c for c in llm.calls if "You write the final answer" in str(c.messages))
    assert "nimbus-analytics.example" not in str(synthesis.messages[0])


async def test_rows_outside_the_users_region_fail_the_step(agent_settings: Settings) -> None:
    llm = FakeLLM().when(INTENT, intent("data_query", goal="Revenue by region"))
    result = await ask(
        make_toolbox(llm, agent_settings, sql=FakeSQL()),
        "Revenue by region",
        user=DEMO_USERS["emea.sales"],
    )
    assert result.runs["S1"].error_kind == "invalid_output"
    answer = result.answer
    assert answer is not None and answer.status == "failed" and answer.tables == []
    assert any("outside your access" in g for g in answer.gaps)


async def test_unmet_item_gets_one_more_planning_round(agent_settings: Settings) -> None:
    first = plan(
        step("S1", "sql", "APAC revenue change", covers=["C1"]),
        step("S2", "documents", "Competitor activity in APAC", covers=["C2"]),
        contract=["C1", "C2"],
    )
    extra = plan(step("S1", "web", "competitor promotions APAC", covers=["C2"]),
                 contract=["C1", "C2"])  # fmt: skip
    llm = (
        FakeLLM()
        .when(INTENT, intent("root_cause", goal="Why APAC fell"))
        .when(SUPPLEMENT, extra)
        .when(PLANNER, first)
        .when(SYNTHESIS + r'.*evidence id="S3"', draft(
            "APAC fell 33.99% [S1]; a competitor ran a 40% discount [S3.1].",
            {"C1": ["S1"], "C2": ["S3"]}))
        .when(SYNTHESIS, draft("APAC fell 33.99% [S1].", {"C1": ["S1"], "C2": []}))
    )  # fmt: skip
    web = FakeWeb()
    docs = FakeDocs(lambda q: no_doc_answer())
    result = await ask(make_toolbox(llm, agent_settings, sql=FakeSQL(), documents=docs, web=web),
                       "Why did APAC fall?")  # fmt: skip

    assert [s.id for s in result.plan] == ["S1", "S2", "S3"] and len(web.calls) == 1
    supplement = next(c for c in llm.calls if "still not answered" in str(c.messages))
    assert "S2 documents: Competitor activity in APAC -> no result" in str(supplement.messages)
    answer = result.answer
    assert answer is not None
    assert answer.status == "complete", answer.gaps
    assert answer.citations == [SQL_CITATION, WEB_SOURCE]
    assert result.budget is not None and result.budget.supplements == 1


async def test_unmet_item_after_the_extra_round_gives_a_partial_answer(
    agent_settings: Settings,
) -> None:
    first = plan(
        step("S1", "sql", "APAC revenue change", covers=["C1"]),
        step("S2", "documents", "Competitor activity in APAC", covers=["C2"]),
        contract=["C1", "C2"],
    )
    llm = (
        FakeLLM()
        .when(INTENT, intent("root_cause", goal="Why APAC fell"))
        .when(PLANNER, first)  # the extra round repeats S2, which is dropped
        .when(SYNTHESIS, draft("APAC fell 33.99% [S1].", {"C1": ["S1"], "C2": []}))
    )
    docs = FakeDocs(lambda q: no_doc_answer())
    result = await ask(make_toolbox(llm, agent_settings, sql=FakeSQL(), documents=docs), "Why?")

    answer = result.answer
    assert answer is not None and answer.status == "partial"
    assert "Not answered: item C2 (no step found evidence for it)." in answer.gaps
    assert "1 of 2 required parts are answered with evidence." in answer.checks
    assert len(docs.calls) == 1


async def test_synthesis_failure_still_returns_the_data(agent_settings: Settings) -> None:
    llm = FakeLLM().when(INTENT, intent("data_query", "table", goal="Revenue by region"))
    result = await ask(make_toolbox(llm, agent_settings, sql=FakeSQL()), "Revenue by region")

    answer = result.answer
    assert answer is not None and answer.status == "partial"
    assert answer.text.startswith("I gathered the evidence below but could not write a summary")
    assert answer.tables and answer.citations == [SQL_CITATION]


async def test_unavailable_model_fails_cleanly(agent_settings: Settings) -> None:
    result = await ask(make_toolbox(FakeLLM(), agent_settings, sql=FakeSQL()), "Revenue?")
    answer = result.answer
    assert answer is not None and answer.status == "failed"
    assert "language model is unavailable" in answer.text
