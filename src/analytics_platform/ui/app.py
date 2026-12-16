"""Streamlit chat for the analytics agent. It only talks to the API, never to the agent directly.

uv run streamlit run src/analytics_platform/ui/app.py
"""

import time
from typing import Any

import httpx
import pandas as pd
import streamlit as st

from analytics_platform.config import get_settings
from analytics_platform.ui.client import ApiClient
from analytics_platform.ui.view import (
    EXAMPLES,
    NODE_LABELS,
    badges,
    md,
    scope_text,
    source_line,
    step_rows,
    trace_line,
    usage_line,
)

API_URL = get_settings().ui_api_url


def client(user_id: str) -> ApiClient:
    return ApiClient(API_URL, user_id)


@st.cache_data(ttl=60, show_spinner=False)
def load_users() -> list[dict[str, Any]]:
    return client("").users()


@st.cache_data(show_spinner=False, max_entries=50)
def load_report(user_id: str, job_id: str, fmt: str) -> bytes:
    return client(user_id).report(job_id, fmt)


def render_table(table: dict[str, Any]) -> None:
    st.caption(md(table["title"]) + (" (first rows only)" if table.get("truncated") else ""))
    st.dataframe(pd.DataFrame(table["rows"], columns=table["columns"]), hide_index=True)


def render_trace(result: dict[str, Any]) -> None:
    st.caption(usage_line(result.get("budget")))
    rows = step_rows(result)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    for step_id, ev in (result.get("evidence") or {}).items():
        detail = ev.get("detail") or {}
        if detail.get("sql"):
            st.markdown(f"**{step_id}** SQL ({detail.get('source')}, {detail.get('method')})")
            st.code(detail["sql"], language="sql")
        if detail.get("code"):
            st.markdown(f"**{step_id}** analysis code")
            st.code(detail["code"], language="python")
    st.markdown("\n".join(f"- {trace_line(e)}" for e in result.get("trace") or []))


def render_answer(user_id: str, job: dict[str, Any]) -> None:
    result = job["result"]
    answer = result["answer"]
    st.markdown(badges(answer))
    st.markdown(md(answer["text"]))
    if answer.get("key_findings") and answer.get("report"):
        st.markdown(
            "**Key findings**\n\n" + "\n".join(f"- {md(f)}" for f in answer["key_findings"])
        )
    for chart in answer.get("charts") or []:
        st.vega_lite_chart(chart["vega_lite"], width="stretch")
    for table in answer.get("tables") or []:
        render_table(table)
    if answer.get("citations"):
        st.markdown(
            "**Sources**\n\n"
            + "\n".join(source_line(n, c) for n, c in enumerate(answer["citations"], start=1))
        )
    if answer.get("report"):
        columns = st.columns(4)
        for column, fmt, mime in ((columns[0], "pdf", "application/pdf"),
                                  (columns[1], "html", "text/html")):  # fmt: skip
            try:
                data = load_report(user_id, job["id"], fmt)
            except httpx.HTTPError:
                column.caption(f"The {fmt.upper()} report is unavailable.")
                continue
            column.download_button(
                f"Download {fmt.upper()} report",
                data,
                file_name=f"report-{answer['report']['report_id']}.{fmt}",
                mime=mime,
                key=f"{job['id']}-{fmt}",
            )
    caveats = [
        ("Checks", answer.get("checks")),
        ("Assumptions", answer.get("assumptions")),
        ("Gaps", answer.get("gaps")),
        ("Warnings", answer.get("warnings")),
    ]
    if any(items for _, items in caveats):
        with st.expander("Checks, assumptions and gaps"):
            for label, items in caveats:
                if items:
                    st.markdown(f"**{label}**\n\n" + "\n".join(f"- {md(i)}" for i in items))
    with st.expander("Agent trace"):
        render_trace(result)


def render_job(user_id: str, job: dict[str, Any]) -> None:
    if job["status"] == "needs_clarification":
        st.markdown(md(job["clarifying_question"] or "Could you clarify the question?"))
        st.caption("Reply below to continue.")
    elif job["status"] == "failed":
        st.error(job.get("error") or "The agent stopped unexpectedly.")
    elif job.get("result") and job["result"].get("answer"):
        render_answer(user_id, job)
    else:
        st.warning("The job finished without an answer.")


def run(user_id: str, prompt: str) -> None:
    api = client(user_id)
    pending = st.session_state.pending
    with st.chat_message("assistant"):
        try:
            job = api.reply(pending, prompt) if pending else api.submit(prompt)
        except httpx.HTTPError as exc:
            st.error(f"The API rejected the request: {exc}")
            return
        after = st.session_state.cursors.get(job["id"], 0)
        started = time.monotonic()
        with st.status(NODE_LABELS["intent"], expanded=True) as box:
            try:
                for event in api.events(job["id"], after=after):
                    after = event.id or after
                    if event.type == "trace":
                        box.update(label=NODE_LABELS.get(event.data["node"], "Working"))
                        box.markdown(trace_line(event.data))
                    elif event.type == "status" and event.data["status"] == "queued":
                        box.update(label="Waiting for a free agent slot")
            except httpx.HTTPError as exc:
                box.update(label="Lost the connection to the API", state="error")
                st.error(str(exc))
                return
            st.session_state.cursors[job["id"]] = after
            job = api.job(job["id"])
            elapsed = time.monotonic() - started
            if job["status"] == "failed":
                box.update(label="Failed", state="error", expanded=False)
            elif job["status"] == "needs_clarification":
                box.update(label="Needs a clarification", state="complete", expanded=False)
            else:
                box.update(label=f"Answered in {elapsed:.0f}s", state="complete", expanded=False)
        render_job(user_id, job)
    st.session_state.messages.append({"role": "assistant", "job": job})
    st.session_state.pending = job["id"] if job["status"] == "needs_clarification" else None


def main() -> None:
    st.set_page_config(
        page_title="Nimbus Analytics Assistant", page_icon=":material/analytics:", layout="wide"
    )
    state = st.session_state
    state.setdefault("messages", [])
    state.setdefault("pending", None)
    state.setdefault("cursors", {})
    state.setdefault("user_id", None)

    try:
        users = load_users()
    except httpx.HTTPError:
        st.error(f"The agent API is not reachable at {API_URL}. Start it with `make api`.")
        st.stop()
    by_id = {u["user_id"]: u for u in users}

    with st.sidebar:
        st.header("Signed in as")
        user_id = st.selectbox(
            "Demo user",
            list(by_id),
            format_func=lambda u: by_id[u]["display_name"],
            label_visibility="collapsed",
        )
        st.caption(scope_text(by_id[user_id]))
        new_conversation = st.button("New conversation", width="stretch")
        if state.user_id != user_id or new_conversation:
            state.messages, state.pending, state.user_id = [], None, user_id
        st.subheader("Try asking")
        queued = None
        for example in EXAMPLES.get(user_id, []):
            if st.button(example, key=f"example-{example}", width="stretch"):
                queued = example
        st.caption(
            "Answers come only from company data, internal documents and public web sources, "
            "each cited. Figures are checked against the data before you see them."
        )

    st.title("Nimbus Analytics Assistant")
    st.caption("Ask about revenue, customers, policies, incidents or competitors.")
    for message in state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(md(message["content"]))
            else:
                render_job(user_id, message["job"])

    placeholder = "Your answer to the question above" if state.pending else "Ask a question"
    # A fixed key keeps the input's identity when its placeholder changes; otherwise the
    # reply typed into it after a clarifying question would be dropped.
    prompt = st.chat_input(placeholder, key="prompt") or queued
    if prompt:
        state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(md(prompt))
        run(user_id, prompt)


main()
