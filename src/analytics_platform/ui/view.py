"""Presentation helpers for the Streamlit app, kept free of Streamlit so they can be tested."""

from typing import Any

NODE_LABELS = {
    "intent": "Understanding the question",
    "clarify": "Reading your answer",
    "refuse": "Checking scope",
    "fast_plan": "Planning",
    "planner": "Planning the analysis",
    "plan_check": "Checking the plan",
    "executor": "Gathering evidence",
    "synthesize": "Writing the answer",
    "validate": "Checking figures and sources",
    "complete": "Checking the answer is complete",
    "render": "Formatting the answer",
}

EXAMPLES = {
    "finance.admin": [
        "Why did revenue drop last quarter?",
        "Show net revenue by region last quarter as a chart",
        "What is the refund policy for enterprise customers?",
        "Prepare a report on competitive pressure in APAC",
    ],
    "emea.sales": [
        "Net revenue by region last quarter",
        "What pricing changes affected EMEA this year?",
        "Why did revenue drop last quarter?",
    ],
    "employee": [
        "What is the refund policy for enterprise customers?",
        "What happened during the APAC outage?",
        "Net revenue by region last quarter",
    ],
}

STATUS_BADGES = {
    "complete": ":green-badge[Complete]",
    "partial": ":orange-badge[Partial answer]",
    "failed": ":red-badge[Could not answer]",
    "refused": ":gray-badge[Out of scope]",
}
CONFIDENCE_BADGES = {
    "high": ":blue-badge[High confidence]",
    "medium": ":violet-badge[Medium confidence]",
    "low": ":gray-badge[Low confidence]",
}
TRACE_CHARS = 280


def md(text: str) -> str:
    """Text safe for st.markdown: "$4.3M ... $0.9M" would otherwise render as LaTeX."""
    return text.replace("$", "\\$")


def badges(answer: dict[str, Any]) -> str:
    parts = [STATUS_BADGES.get(answer["status"], answer["status"])]
    if answer["status"] in ("complete", "partial"):
        parts.append(CONFIDENCE_BADGES.get(answer["confidence"], answer["confidence"]))
    return " ".join(parts)


def scope_text(user: dict[str, Any]) -> str:
    regions = user.get("region_scope")
    where = "all regions" if regions is None else ", ".join(regions) + " only"
    groups = ", ".join(user.get("groups") or []) or "no groups"
    return f"Sees {where}; documents for {groups}."


def trace_line(event: dict[str, Any]) -> str:
    message = event["message"]
    if len(message) > TRACE_CHARS:
        message = message[: TRACE_CHARS - 1] + "…"
    return f"**{NODE_LABELS.get(event['node'], event['node'])}** · {md(message)}"


def source_line(n: int, citation: dict[str, Any]) -> str:
    title = md(citation["title"])
    if citation.get("url"):
        title = f"[{title}]({citation['url']})"
    detail = f" — {md(citation['detail'])}" if citation.get("detail") else ""
    if citation["source_type"] == "sql":
        detail = ""  # the query itself is shown in the agent trace
    return f"{n}. {title}{detail}"


def step_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per plan step: what it did and how it went."""
    runs = result.get("runs") or {}
    evidence = result.get("evidence") or {}
    rows = []
    for step in result.get("plan") or []:
        run = runs.get(step["id"]) or {}
        ev = evidence.get(step["id"])
        outcome = run.get("status", "pending")
        if outcome == "done" and ev is not None and not ev["found"]:
            outcome = "no result"
        note = run.get("error") or run.get("fallback") or ""
        rows.append(
            {
                "step": step["id"],
                "tool": step["tool"],
                "input": step["input"] or "(chart of the previous table)",
                "outcome": outcome,
                "attempts": run.get("attempts", 0),
                "seconds": run.get("duration_s", 0.0),
                "note": note,
            }
        )
    return rows


def usage_line(budget: dict[str, Any] | None) -> str:
    if not budget:
        return ""
    return (
        f"{budget['llm_calls']} LLM calls · {budget['tool_calls']} tool calls · "
        f"\\${budget['cost_usd']:.4f} · {budget['revisions']} rewrites · "
        f"{budget['supplements']} extra planning rounds"
    )
