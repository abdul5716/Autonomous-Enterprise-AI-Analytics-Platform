from collections.abc import Iterator
from pathlib import Path
from typing import cast

import httpx
import pytest
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import analytics_platform.ui.client as client_module
from analytics_platform.ui.client import ApiClient
from analytics_platform.ui.view import badges, md, scope_text, source_line, step_rows, trace_line

APP = str(Path(__file__).parents[2] / "src/analytics_platform/ui/app.py")


@pytest.fixture
def app(http: TestClient, monkeypatch: pytest.MonkeyPatch) -> Iterator[AppTest]:
    """The real Streamlit app, talking to the real API in-process (with a fake LLM)."""
    monkeypatch.setattr(
        client_module,
        "ApiClient",
        lambda base_url, user_id: ApiClient("", user_id, client=cast(httpx.Client, http)),
    )
    st.cache_data.clear()
    yield AppTest.from_file(APP, default_timeout=30).run()
    st.cache_data.clear()


def markdown(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_user_selector_shows_each_users_scope(app: AppTest) -> None:
    assert [o for o in app.selectbox[0].options] == [
        "Fiona Park (Finance)",
        "Marco Rossi (EMEA Sales Manager)",
        "Sam Lee (Employee)",
    ]
    app.selectbox[0].set_value("emea.sales").run()
    assert any("Sees EMEA only" in c.value for c in app.caption)


def test_question_gets_a_cited_answer_with_checks_and_trace(app: AppTest) -> None:
    app.chat_input[0].set_value("What is the enterprise refund policy?").run()

    assert not app.exception
    text = markdown(app)
    assert "A 30-day pro-rated refund applies [1]." in text
    assert ":green-badge[Complete]" in text
    assert "1. EMEA pricing change memo" in text
    labels = [e.label for e in app.expander]
    assert "Checks, assumptions and gaps" in labels and "Agent trace" in labels
    assert [s.label for s in app.status] == [
        s.label for s in app.status if "Answered in" in s.label
    ]


def test_clarifying_question_is_answered_in_the_chat(app: AppTest) -> None:
    app.chat_input[0].set_value("How is performance by region?").run()
    assert "Which metric: revenue or refunds?" in markdown(app)
    assert app.session_state.pending is not None

    app.chat_input[0].set_value("revenue").run()
    assert "EMEA fell 28.7% [1]." in markdown(app)
    assert app.session_state.pending is None
    assert len(app.dataframe) >= 2  # the result table and the trace's step table


def test_example_button_asks_the_question(app: AppTest) -> None:
    next(b for b in app.button if "refund policy" in b.label).click().run()
    assert "A 30-day pro-rated refund applies [1]." in markdown(app)


def test_report_offers_downloads(app: AppTest) -> None:
    app.chat_input[0].set_value("Write a report on the refund policy").run()
    assert not app.exception
    assert "Key findings" in markdown(app)
    assert [b.proto.label for b in app.get("download_button")] == [
        "Download PDF report",
        "Download HTML report",
    ]


def test_api_down_shows_how_to_start_it(monkeypatch: pytest.MonkeyPatch) -> None:
    class Down(ApiClient):
        def users(self) -> list[dict[str, object]]:
            raise httpx.ConnectError("refused")

    monkeypatch.setattr(client_module, "ApiClient", Down)
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert "Start it with `make api`" in at.error[0].value


def test_view_helpers() -> None:
    assert md("$4.32M to $0.88M") == "\\$4.32M to \\$0.88M"
    assert badges({"status": "partial", "confidence": "low"}) == (
        ":orange-badge[Partial answer] :gray-badge[Low confidence]"
    )
    assert badges({"status": "refused", "confidence": "high"}) == ":gray-badge[Out of scope]"
    assert scope_text({"region_scope": ["EMEA"], "groups": ["sales"]}) == (
        "Sees EMEA only; documents for sales."
    )
    long = trace_line({"node": "validate", "message": "x" * 500})
    assert long.startswith("**Checking figures and sources** · ") and long.endswith("…")
    web = {"source_type": "web", "title": "Orbit $99", "url": "https://x.example", "detail": None}
    assert source_line(2, web) == "2. [Orbit \\$99](https://x.example)"
    result = {
        "plan": [{"id": "S1", "tool": "sql", "input": "q"}, {"id": "S2", "tool": "chart",
                  "input": ""}],
        "runs": {"S1": {"status": "done", "attempts": 2, "duration_s": 1.5},
                 "S2": {"status": "skipped", "error": "needs S1"}},
        "evidence": {"S1": {"found": False}},
    }  # fmt: skip
    rows = step_rows(result)
    assert [(r["outcome"], r["note"]) for r in rows] == [("no result", ""), ("skipped", "needs S1")]
    assert rows[1]["input"] == "(chart of the previous table)"
