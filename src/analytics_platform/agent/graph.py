"""The agent graph: understand, (clarify), plan, check, execute in waves, answer, validate.

After the answer is drafted it is validated (figures, citations, a groundedness judge) and
rewritten once if needed; whatever still fails is removed. A deterministic completion judge
then decides whether every contract item is answered, and may plan one more round of steps
for items that no evidence covered.
"""

import asyncio
from datetime import date
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from analytics_platform.agent.models import (
    AgentState,
    Answer,
    Budget,
    DraftAnswer,
    Evidence,
    Intent,
    Issue,
    Plan,
    StepRun,
    TraceEvent,
)
from analytics_platform.agent.planning import (
    append_steps,
    check_plan,
    ensure_chart,
    fast_plan,
    prune,
)
from analytics_platform.agent.prompts import (
    INTENT_SYSTEM,
    PLANNER_SYSTEM,
    REPORT_RULES,
    SUPPLEMENT_REQUEST,
    SYNTHESIS_SYSTEM,
)
from analytics_platform.agent.render import (
    build_answer,
    build_report,
    describe_checks,
    publish_report,
    unmet_gaps,
)
from analytics_platform.agent.steps import execute_step, unique_citations
from analytics_platform.agent.toolbox import Toolbox
from analytics_platform.agent.validation import (
    check_draft,
    evidence_block,
    judge_completion,
    judge_grounding,
    revision_request,
    strip_statements,
    validate_evidence,
)
from analytics_platform.llm import BaseLLM, LLMError, Message, ModelTier, Usage, track_usage
from analytics_platform.security import UserContext

Node = Literal[
    "intent", "clarify", "refuse", "fast_plan", "planner", "plan_check", "executor",
    "synthesize", "validate", "complete", "render",
]  # fmt: skip

REFUSAL = (
    "I can help with questions about Nimbus Analytics' business: company data, internal "
    "documents, and public market information. This request is outside that scope."
)


def _event(node: str, message: str) -> list[TraceEvent]:
    return [TraceEvent(node=node, message=message)]


def _charge(budget: Budget, usage: Usage) -> Budget:
    return budget.model_copy(
        update={
            "llm_calls": budget.llm_calls + usage.calls,
            "cost_usd": budget.cost_usd + usage.cost_usd,
        }
    )


def _user_line(user: UserContext) -> str:
    scope = ", ".join(user.region_scope) if user.region_scope else "all regions"
    return f"{user.display_name} (groups: {', '.join(user.groups) or 'none'}; sees {scope})"


async def classify_intent(llm: BaseLLM, text: str, user: UserContext) -> Intent:
    """Request type, output format and any blocking ambiguity; the router acts on this."""
    messages: list[Message] = [
        {
            "role": "system",
            "content": INTENT_SYSTEM.format(today=date.today().isoformat(), user=_user_line(user)),
        },
        {"role": "user", "content": text},
    ]
    return await llm.structured(messages, Intent, tier=ModelTier.FAST)


def request_text(state: AgentState) -> str:
    """The question plus any clarification answers, as the tools should see it."""
    extra = state.get("clarifications") or []
    return state["question"] + ("\n" + "\n".join(extra) if extra else "")


def build_graph(
    toolbox: Toolbox, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    llm, settings = toolbox.llm, toolbox.settings

    async def intent_node(state: AgentState) -> dict[str, Any]:
        budget = state.get("budget") or Budget.from_settings(settings)
        try:
            with track_usage() as usage:
                intent = await classify_intent(llm, request_text(state), state["user"])
        except LLMError as exc:
            return {
                "budget": _charge(budget, usage),
                "error": f"the language model is unavailable ({exc})",
                "trace": _event("intent", f"Failed: {exc}"),
            }
        return {
            "intent": intent,
            "budget": _charge(budget, usage),
            "trace": _event("intent", f"{intent.request_type} -> {intent.output_format}: "
                            f"{intent.goal}"),
        }  # fmt: skip

    def route_intent(state: AgentState) -> Node:
        if state.get("error"):
            return "render"
        intent = state["intent"]
        if intent.request_type == "out_of_scope":
            return "refuse"
        asked = len(state.get("clarifications") or [])
        if (
            intent.ambiguity
            and intent.clarifying_question
            and asked < (settings.agent_max_clarifications)
        ):
            return "clarify"
        if fast_plan(intent, state["question"]) is not None:
            return "fast_plan"
        return "planner"

    def clarify_node(state: AgentState) -> dict[str, Any]:
        intent = state["intent"]
        reply = interrupt({"question": intent.clarifying_question, "ambiguity": intent.ambiguity})
        return {
            "clarifications": [
                *(state.get("clarifications") or []),
                f"Clarification - Q: {intent.clarifying_question} A: {reply}",
            ],
            "trace": _event("clarify", f"User answered: {reply}"),
        }

    def refuse_node(state: AgentState) -> dict[str, Any]:
        return {
            "answer": Answer(status="refused", text=REFUSAL, confidence="high"),
            "trace": _event("refuse", "Out of scope"),
        }

    def fast_plan_node(state: AgentState) -> dict[str, Any]:
        plan = fast_plan(state["intent"], request_text(state))
        assert plan is not None
        return {
            "contract": plan.contract,
            "plan": plan.steps,
            "plan_problems": [],
            "fast_path": True,
            "trace": _event("fast_plan", f"Single-tool plan: {plan.steps[0].tool}"),
        }

    async def planner_node(state: AgentState) -> dict[str, Any]:
        intent = state["intent"]
        catalog = toolbox.sql.compiler.model.catalog_text() if toolbox.sql else "(unavailable)"
        system = PLANNER_SYSTEM.format(
            today=date.today().isoformat(),
            user=_user_line(state["user"]),
            catalog=catalog,
            max_steps=settings.agent_max_plan_steps,
        )
        request = (
            f"Request: {request_text(state)}\nGoal: {intent.goal}\n"
            f"Requested output: {intent.output_format}\n"
            f"Available tools: {', '.join(sorted(toolbox.available()))}"
        )
        missing = state.get("missing") or []
        existing = state.get("plan") or []
        room = settings.agent_max_plan_steps - len(existing)
        if missing:
            request += "\n\n" + SUPPLEMENT_REQUEST.format(
                steps=_step_outcomes(state),
                missing="\n".join(
                    f"{c.id}: {c.description}" for c in state["contract"] if c.id in missing
                ),
                room=room,
                next_id=len(existing) + 1,
            )
        messages: list[Message] = [
            {"role": "system", "content": system},
            {"role": "user", "content": request},
        ]
        budget = state["budget"]
        problems = state.get("plan_problems") or []
        if problems and existing and not missing:
            previous = Plan(contract=state["contract"], steps=existing)
            messages += [
                {"role": "assistant", "content": previous.model_dump_json()},
                {"role": "user", "content": "Fix these problems:\n- " + "\n- ".join(problems)},
            ]
            budget = budget.model_copy(update={"replans": budget.replans + 1})
        try:
            with track_usage() as usage:
                plan = await llm.structured(messages, Plan, tier=ModelTier.STRONG)
        except LLMError as exc:
            return {
                "budget": _charge(budget, usage),
                "missing": [],
                "error": f"the planner is unavailable ({exc})",
                "trace": _event("planner", f"Failed: {exc}"),
            }
        if missing:
            steps = append_steps(existing, plan.steps[:room])
            added = steps[len(existing) :]
            return {
                "plan": steps,
                "budget": _charge(budget, usage),
                "trace": _event("planner", "More steps for " + ", ".join(missing) + ": "
                                + _plan_summary(added)),
            }  # fmt: skip
        plan = ensure_chart(plan, intent)
        return {
            "contract": plan.contract,
            "plan": plan.steps,
            "budget": _charge(budget, usage),
            "trace": _event("planner", _plan_summary(plan.steps)),
        }

    def route_planner(state: AgentState) -> Node:
        return "render" if state.get("error") else "plan_check"

    def plan_check_node(state: AgentState) -> dict[str, Any]:
        plan = Plan(contract=state["contract"], steps=state["plan"])
        problems = check_plan(plan, toolbox.available(), settings.agent_max_plan_steps)
        ran = state.get("runs") or {}
        rounds = state.get("rounds", 0) + 1
        if ran:  # a supplementary round: keep what ran, drop invalid new steps
            new = {s.id for s in plan.steps if s.id not in ran}
            bad = {k: v for k, v in problems.items() if k in new}
            steps, _ = prune(plan, bad)
            runs = {**ran, **{s.id: StepRun(step_id=s.id) for s in steps if s.id not in ran}}
            dropped = "; ".join(m for ms in bad.values() for m in ms)
            return {
                "plan": steps,
                "runs": runs,
                "missing": [],
                "rounds": rounds,
                "trace": _event(
                    "plan_check",
                    f"{len(runs) - len(ran)} new steps ready"
                    + (f"; dropped: {dropped}" if dropped else ""),
                ),
            }
        messages = [m for ms in problems.values() for m in ms]
        budget = state["budget"]
        if messages and budget.replans < budget.max_replans:
            return {"plan_problems": messages, "trace": _event("plan_check", "; ".join(messages))}
        steps, gaps = prune(plan, problems) if messages else (plan.steps, [])
        return {
            "plan": steps,
            "plan_problems": [],
            "runs": {s.id: StepRun(step_id=s.id) for s in steps},
            "evidence": {},
            "gaps": gaps,
            "rounds": rounds,
            "trace": _event(
                "plan_check",
                f"{len(steps)} steps ready" + (f"; dropped: {'; '.join(messages)}" if messages
                                               else ""),
            ),
        }  # fmt: skip

    def route_plan(state: AgentState) -> Node:
        if state.get("plan_problems"):
            return "planner"
        if any(r.status == "pending" for r in (state.get("runs") or {}).values()):
            return "executor"
        return "render" if state.get("rounds", 1) > 1 else "synthesize"

    async def executor_node(state: AgentState) -> dict[str, Any]:
        runs = {k: v.model_copy() for k, v in state["runs"].items()}
        evidence: dict[str, Evidence] = dict(state.get("evidence") or {})
        budget = state["budget"]
        events: list[TraceEvent] = []

        for step in state["plan"]:
            run = runs[step.id]
            if run.status != "pending":
                continue
            blocked = [
                d
                for d in step.depends_on
                if runs[d].status in ("failed", "skipped")
                or (runs[d].status == "done" and not evidence[d].found)
            ]
            if blocked:
                run.status, run.error = (
                    "skipped",
                    f"needs {', '.join(blocked)}, which had no result",
                )
                events += _event("executor", f"{step.id} skipped: {run.error}")

        pending = [s for s in state["plan"] if runs[s.id].status == "pending"]
        reason = budget.exhausted()
        if reason:
            for step in pending:
                runs[step.id].status, runs[step.id].error = "skipped", f"not run: {reason}"
            events += _event("executor", f"Stopped: {reason}")
            return {"runs": runs, "trace": events}

        ready = [s for s in pending if all(runs[d].status == "done" for d in s.depends_on)]
        if not ready:
            for step in pending:
                runs[step.id].status, runs[step.id].error = "skipped", "dependencies never ran"
            return {"runs": runs, "trace": events}
        results = await asyncio.gather(
            *(
                execute_step(s, {d: evidence[d] for d in s.depends_on}, state["user"], toolbox)
                for s in ready
            )
        )
        for step, (ev, run, usage) in zip(ready, results, strict=True):
            if ev is not None:
                ev, problems = validate_evidence(ev, state["user"])
                if problems:
                    run.status, run.error_kind = "failed", "invalid_output"
                    run.error = "result rejected: " + "; ".join(problems)
                else:
                    evidence[step.id] = ev
            runs[step.id] = run
            budget = _charge(budget, usage).model_copy(
                update={"tool_calls": budget.tool_calls + run.attempts}
            )
            outcome = (
                f"done{' (no result)' if not evidence[step.id].found else ''}"
                if run.status == "done"
                else f"failed ({run.error_kind}): {run.error}"
            )
            fallback = f"; fallback: {run.fallback}" if run.fallback else ""
            events += _event(
                "executor", f"{step.id} {step.tool} {outcome}; attempts {run.attempts}{fallback}"
            )
        return {"runs": runs, "evidence": evidence, "budget": budget, "trace": events}

    def route_executor(state: AgentState) -> Node:
        if any(r.status == "pending" for r in state["runs"].values()):
            return "executor"
        return "synthesize"

    async def synthesize_node(state: AgentState) -> dict[str, Any]:
        evidence = state.get("evidence") or {}
        found = [ev for ev in evidence.values() if ev.found]
        if not found:
            return {
                "draft": None,
                "revise": False,
                "trace": _event("synthesize", "No evidence to answer from"),
            }
        intent = state["intent"]
        runs = state.get("runs") or {}
        failures = [
            f"{sid}: {r.status} - {r.error}" for sid, r in runs.items() if r.status != "done"
        ] + [f"{ev.step_id}: no result - {ev.summary}" for ev in evidence.values() if not ev.found]
        assumptions = _assumptions(state)
        system = SYNTHESIS_SYSTEM.format(
            report_rules=REPORT_RULES if intent.output_format == "report" else "",
            goal=intent.goal,
            contract="\n".join(f"{c.id}: {c.description}" for c in state["contract"]),
            assumptions="\n".join(f"- {a}" for a in assumptions) or "(none)",
            evidence=evidence_block(found),
            failures="\n".join(failures) or "(none)",
        )
        messages: list[Message] = [
            {"role": "system", "content": system},
            {"role": "user", "content": request_text(state)},
        ]
        budget = state["budget"]
        previous, validation = state.get("draft"), state.get("validation")
        revising = bool(state.get("revise") and previous and validation)
        if revising:
            assert previous is not None and validation is not None
            messages += [
                {"role": "assistant", "content": previous.model_dump_json()},
                {"role": "user", "content": revision_request(validation)},
            ]
            budget = budget.model_copy(update={"revisions": budget.revisions + 1})
        try:
            with track_usage() as usage:
                draft = await llm.structured(messages, DraftAnswer, tier=ModelTier.STRONG)
        except LLMError as exc:
            return {
                "draft": previous if revising else None,
                "revise": False,
                "budget": _charge(budget, usage),
                "error": None if revising else f"the answer could not be written ({exc})",
                "trace": _event("synthesize", f"Failed: {exc}"),
            }
        return {
            "draft": draft,
            "revise": False,
            "assumptions": assumptions,
            "budget": _charge(budget, usage),
            "trace": _event(
                "synthesize",
                f"{'Revised draft' if revising else 'Draft'} written "
                f"(confidence {draft.confidence})",
            ),
        }

    async def validate_node(state: AgentState) -> dict[str, Any]:
        draft = state.get("draft")
        if draft is None:
            return {"validation": None, "revise": False}
        evidence = state.get("evidence") or {}
        context = [request_text(state), *(state.get("assumptions") or [])]
        validation = check_draft(draft, evidence, context)
        budget = state["budget"]
        can_revise = budget.revisions < budget.max_revisions and budget.exhausted() is None
        if settings.agent_grounding_judge and not (validation.major and can_revise):
            # Figures that are already wrong get rewritten first; the judge reads the rewrite.
            reason = budget.exhausted()
            issues: list[Issue] = []
            note: str | None = None
            if reason:
                note = f"The grounding review was skipped: {reason}."
            else:
                with track_usage() as usage:
                    issues, note = await judge_grounding(llm, draft, evidence)
                budget = _charge(budget, usage)
            validation = validation.model_copy(
                update={
                    "issues": validation.issues + issues,
                    "judged": note is None,
                    "judge_note": note,
                }
            )
        revise = bool(validation.major) and can_revise
        summary = (
            f"{validation.numbers_checked} figures checked; "
            f"{len(validation.issues)} issues ({len(validation.major)} major)"
        )
        if validation.issues:
            summary += ": " + "; ".join(f"[{i.check}] {i.message}" for i in validation.issues)
        if not validation.judged and validation.judge_note:
            summary += f"; {validation.judge_note}"
        return {
            "validation": validation,
            "revise": revise,
            "budget": budget,
            "trace": _event("validate", summary + ("; revising" if revise else "")),
        }

    def route_validate(state: AgentState) -> Node:
        return "synthesize" if state.get("revise") else "complete"

    def complete_node(state: AgentState) -> dict[str, Any]:
        draft, validation = state.get("draft"), state.get("validation")
        removed: list[str] = []
        if draft is not None and validation is not None and validation.major:
            draft, removed = strip_statements(draft, validation.major)
        evidence = state.get("evidence") or {}
        completion = judge_completion(state["contract"], state["plan"], evidence, draft)
        uncovered = [i.item_id for i in completion if not i.met and not i.evidence]
        budget = state["budget"]
        supplement = bool(
            uncovered
            and not state.get("fast_path")
            and not state.get("error")
            and budget.supplements < budget.max_supplements
            and budget.exhausted() is None
            and len(state["plan"]) < settings.agent_max_plan_steps
        )
        met = sum(i.met for i in completion)
        message = f"{met} of {len(completion)} contract items met"
        unmet = [f"{i.item_id} ({i.reason})" for i in completion if not i.met]
        if unmet:
            message += "; not met: " + ", ".join(unmet)
        if removed:
            message += f"; removed {len(removed)} unsupported statement(s)"
        if supplement:
            message += f"; planning more steps for {', '.join(uncovered)}"
            budget = budget.model_copy(update={"supplements": budget.supplements + 1})
        return {
            "draft": draft,
            "removed": removed,
            "completion": completion,
            "missing": uncovered if supplement else [],
            "budget": budget,
            "trace": _event("complete", message),
        }

    def route_complete(state: AgentState) -> Node:
        return "planner" if state.get("missing") else "render"

    def render_node(state: AgentState) -> dict[str, Any]:
        draft = state.get("draft")
        evidence = state.get("evidence") or {}
        completion = state.get("completion") or []
        error = state.get("error")
        gaps = list(state.get("gaps") or [])
        gaps += [
            f"{r.step_id} ({_step_tool(state, r.step_id)}) {r.status}: {r.error}"
            for r in (state.get("runs") or {}).values()
            if r.status != "done"
        ]
        if draft is None:
            found = [ev for ev in evidence.values() if ev.found]
            text = "I could not find evidence to answer this question."
            if found:
                text = "I gathered the evidence below but could not write a summary of it."
            if error:
                text += f" Reason: {error}."
            answer = Answer(
                status="partial" if found else "failed",
                text=text,
                tables=[ev.table for ev in found if ev.table is not None and ev.tool != "chart"],
                charts=[ev.chart for ev in found if ev.chart is not None],
                citations=unique_citations([ev.citations for ev in found]),
                gaps=list(dict.fromkeys(unmet_gaps(completion) + gaps))
                or ["No step produced usable evidence."],
                assumptions=_assumptions(state),
                warnings=list(dict.fromkeys(w for ev in evidence.values() for w in ev.warnings)),
                confidence="low",
                checks=describe_checks(None, completion, revisions=0, removed=[]),
            )
            return {"answer": answer, "trace": _event("render", f"Answer {answer.status}")}
        answer = build_answer(
            draft,
            evidence,
            completion=completion,
            gaps=gaps,
            assumptions=state.get("assumptions") or [],
            validation=state.get("validation"),
            removed=state.get("removed") or [],
            revisions=state["budget"].revisions,
        )
        if state["intent"].output_format == "report":
            report = build_report(
                draft, answer, evidence, question=state["question"], user=state["user"]
            )
            links, problems = publish_report(report, settings.artifacts_dir)
            answer = answer.model_copy(
                update={"report": links, "warnings": answer.warnings + problems}
            )
        return {"answer": answer, "trace": _event("render", f"Answer {answer.status}")}

    graph = StateGraph(AgentState)
    graph.add_node("intent", intent_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("refuse", refuse_node)
    graph.add_node("fast_plan", fast_plan_node)
    graph.add_node("planner", planner_node)
    graph.add_node("plan_check", plan_check_node)
    graph.add_node("executor", executor_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("validate", validate_node)
    graph.add_node("complete", complete_node)
    graph.add_node("render", render_node)

    graph.add_edge(START, "intent")
    graph.add_conditional_edges(
        "intent", route_intent, ["refuse", "clarify", "fast_plan", "planner", "render"]
    )
    graph.add_edge("clarify", "intent")
    graph.add_edge("refuse", END)
    graph.add_edge("fast_plan", "plan_check")
    graph.add_conditional_edges("planner", route_planner, ["plan_check", "render"])
    graph.add_conditional_edges(
        "plan_check", route_plan, ["planner", "executor", "synthesize", "render"]
    )
    graph.add_conditional_edges("executor", route_executor, ["executor", "synthesize"])
    graph.add_edge("synthesize", "validate")
    graph.add_conditional_edges("validate", route_validate, ["synthesize", "complete"])
    graph.add_conditional_edges("complete", route_complete, ["planner", "render"])
    graph.add_edge("render", END)
    return graph.compile(checkpointer=checkpointer)


def _plan_summary(steps: list[Any]) -> str:
    return "; ".join(
        f"{s.id} {s.tool}: {s.input}" + (f" (searches: {', '.join(s.queries)})" if s.queries
                                         else "")
        for s in steps
    )  # fmt: skip


def _step_outcomes(state: AgentState) -> str:
    runs, evidence = state.get("runs") or {}, state.get("evidence") or {}
    lines = []
    for step in state.get("plan") or []:
        run, ev = runs.get(step.id), evidence.get(step.id)
        if ev is not None:
            outcome = "found evidence" if ev.found else f"no result: {ev.summary[:200]}"
        elif run is not None:
            outcome = f"{run.status}: {run.error}"
        else:
            outcome = "not run"
        lines.append(f"{step.id} {step.tool}: {step.input} -> {outcome}")
    return "\n".join(lines)


def _step_tool(state: AgentState, step_id: str) -> str:
    return next((s.tool for s in state.get("plan") or [] if s.id == step_id), "?")


def _assumptions(state: AgentState) -> list[str]:
    found = [ev for ev in (state.get("evidence") or {}).values() if ev.found]
    return list(dict.fromkeys(a for ev in found for a in ev.assumptions))
