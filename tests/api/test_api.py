import asyncio
from collections.abc import AsyncIterator
from typing import cast

import httpx
from fastapi.testclient import TestClient

from analytics_platform.agent.models import TraceEvent
from analytics_platform.agent.service import AgentService, RunResult
from analytics_platform.api.jobs import JobManager
from analytics_platform.observability.audit import MemoryAuditLog
from analytics_platform.security import DEMO_USERS, UserContext
from analytics_platform.ui.client import ApiClient, ServerEvent, parse_sse


def api(http: TestClient, user: str = "finance.admin") -> ApiClient:
    return ApiClient("", user, client=cast(httpx.Client, http))  # TestClient speaks httpx


def follow(client: ApiClient, job_id: str, after: int = 0) -> list[ServerEvent]:
    return list(client.events(job_id, after=after))


def test_requests_need_a_demo_user(http: TestClient) -> None:
    assert http.post("/jobs", json={"question": "Refund policy?"}).status_code == 401
    assert http.post("/jobs", json={"question": "Refunds?"},
                     headers={"X-Demo-User": "mallory"}).status_code == 401  # fmt: skip
    users = http.get("/users").json()
    assert {u["user_id"]: u["region_scope"] for u in users}["emea.sales"] == ["EMEA"]


def test_job_streams_progress_then_the_answer(http: TestClient) -> None:
    client = api(http)
    job = client.submit("What is the enterprise refund policy?")
    assert job["status"] in ("queued", "running", "done")

    events = follow(client, job["id"])
    kinds = [e.type for e in events]
    assert kinds[:2] == ["status", "status"] and kinds[-2:] == ["result", "status"]
    assert [e.data["status"] for e in events if e.type == "status"] == ["queued", "running", "done"]
    nodes = [e.data["node"] for e in events if e.type == "trace"]
    assert nodes[0] == "intent" and "validate" in nodes and nodes[-1] == "render"
    assert [e.id for e in events] == list(range(1, len(events) + 1))

    done = client.job(job["id"])
    assert done["status"] == "done"
    answer = done["result"]["answer"]
    assert answer["status"] == "complete" and answer["text"].endswith("[1].")
    assert done["result"]["evidence"]["S1"]["tool"] == "documents"


def test_reconnecting_resumes_after_the_last_event(http: TestClient) -> None:
    client = api(http)
    job = client.submit("What is the enterprise refund policy?")
    events = follow(client, job["id"])
    rest = follow(client, job["id"], after=3)
    assert [e.id for e in rest] == [e.id for e in events[3:]]
    headers = {"X-Demo-User": "finance.admin", "Last-Event-ID": "5"}
    with_header = http.get(f"/jobs/{job['id']}/events", headers=headers)
    assert next(e.id for e in parse_sse(with_header.text.splitlines())) == 6


def test_jobs_are_private_to_their_user(http: TestClient) -> None:
    job = api(http).submit("What is the enterprise refund policy?")
    follow(api(http), job["id"])
    other = http.get(f"/jobs/{job['id']}", headers={"X-Demo-User": "emea.sales"})
    assert other.status_code == 404
    assert http.get("/jobs", headers={"X-Demo-User": "emea.sales"}).json() == []
    mine = http.get("/jobs", headers={"X-Demo-User": "finance.admin"}).json()
    assert [j["id"] for j in mine] == [job["id"]] and mine[0]["result"] is None


def test_clarifying_question_pauses_the_job_until_the_user_replies(http: TestClient) -> None:
    client = api(http)
    job = client.submit("How is performance by region?")
    first = follow(client, job["id"])
    assert first[-1].data == {
        "status": "needs_clarification",
        "clarifying_question": "Which metric: revenue or refunds?",
    }
    assert client.job(job["id"])["clarifying_question"] == "Which metric: revenue or refunds?"

    client.reply(job["id"], "revenue")
    second = follow(client, job["id"], after=first[-1].id or 0)
    assert second[-1].data["status"] == "done"
    assert any(e.type == "trace" and e.data["node"] == "clarify" for e in second)
    assert client.job(job["id"])["result"]["answer"]["text"] == "EMEA fell 28.7% [1]."

    again = http.post(f"/jobs/{job['id']}/reply", json={"reply": "refunds"},
                      headers={"X-Demo-User": "finance.admin"})  # fmt: skip
    assert again.status_code == 409


def test_report_downloads_only_for_the_owner(http: TestClient) -> None:
    client = api(http)
    job = client.submit("Write a report on the refund policy")
    follow(client, job["id"])
    assert b"Refund policy" in client.report(job["id"], "html")
    assert client.report(job["id"], "pdf").startswith(b"%PDF")
    stranger = http.get(f"/jobs/{job['id']}/report.pdf", headers={"X-Demo-User": "employee"})
    assert stranger.status_code == 404

    plain = client.submit("What is the enterprise refund policy?")
    follow(client, plain["id"])
    missing = http.get(f"/jobs/{plain['id']}/report.html", headers={"X-Demo-User": "finance.admin"})
    assert missing.status_code == 404


def test_question_length_is_validated(http: TestClient) -> None:
    response = http.post("/jobs", json={"question": "x" * 2001},
                         headers={"X-Demo-User": "finance.admin"})  # fmt: skip
    assert response.status_code == 422


def test_server_sent_events_parse_with_comments_and_multiline_data() -> None:
    lines = [": keep-alive", "", "id: 1", "event: trace", 'data: {"a":', "data: 1}", "",
             "id: 2", "event: status", 'data: {"status": "done"}', ""]  # fmt: skip
    assert list(parse_sse(lines)) == [
        ServerEvent(1, "trace", {"a": 1}),
        ServerEvent(2, "status", {"status": "done"}),
    ]


# --- the job manager without HTTP ----------------------------------------------------------------


class GatedService(AgentService):
    """Each run emits one trace event, then waits until the test opens the gate."""

    def __init__(self, *, fail: bool = False) -> None:
        self.gate = asyncio.Event()
        self.fail = fail

    def start(self, question: str, user: UserContext, thread_id: str) -> AsyncIterator[TraceEvent]:
        return self._run(question)

    async def _run(self, question: str) -> AsyncIterator[TraceEvent]:
        yield TraceEvent(node="intent", message=question)
        await self.gate.wait()
        if self.fail:
            raise RuntimeError("database password is hunter2")

    async def result(self, thread_id: str) -> RunResult:
        return RunResult(thread_id=thread_id, status="answered")


async def test_jobs_beyond_the_concurrency_limit_wait_their_turn() -> None:
    agent = GatedService()
    manager = JobManager(agent, max_concurrent=1)
    user = DEMO_USERS["finance.admin"]
    first, second = manager.submit("one", user), manager.submit("two", user)
    await asyncio.sleep(0.05)
    assert (first.status, second.status) == ("running", "queued")
    assert manager.active == 2

    agent.gate.set()
    await asyncio.gather(*(j.task for j in (first, second) if j.task))
    assert (first.status, second.status) == ("done", "done")
    events = [e async for e in manager.events(second, heartbeat_s=0.01)]
    assert [e.type for e in events if e is not None][-2:] == ["result", "status"]


async def test_a_crashing_run_fails_the_job_without_leaking_details() -> None:
    agent = GatedService(fail=True)
    manager = JobManager(agent)
    job = manager.submit("one", DEMO_USERS["finance.admin"])
    agent.gate.set()
    assert job.task is not None
    await job.task
    assert job.status == "failed"
    assert job.error == "The agent stopped unexpectedly. Please try again."
    assert "hunter2" not in str([e.data for e in job.events])


async def test_live_followers_get_keep_alives_and_new_events() -> None:
    agent = GatedService()
    manager = JobManager(agent)
    job = manager.submit("one", DEMO_USERS["finance.admin"])
    received: list[str] = []

    async def follow_job() -> None:
        async for event in manager.events(job, heartbeat_s=0.01):
            received.append("tick" if event is None else event.type)

    follower = asyncio.create_task(follow_job())
    await asyncio.sleep(0.1)
    assert "tick" in received and "trace" in received and "result" not in received
    agent.gate.set()
    await asyncio.wait_for(follower, 1)
    assert received[-2:] == ["result", "status"]


async def test_finished_jobs_are_evicted_oldest_first() -> None:
    agent = GatedService()
    agent.gate.set()
    manager = JobManager(agent, max_jobs=2)
    user = DEMO_USERS["finance.admin"]
    jobs = []
    for n in range(3):
        job = manager.submit(str(n), user)
        assert job.task is not None
        await job.task
        jobs.append(job)
    manager.submit("3", user)
    assert manager.get(jobs[0].id, user) is None and manager.get(jobs[2].id, user) is not None


def test_finished_jobs_are_audited_and_only_leadership_reads_the_log(
    http: TestClient, audit: MemoryAuditLog
) -> None:
    client = api(http, "emea.sales")
    job = client.submit("What is the enterprise refund policy?")
    follow(client, job["id"])

    (record,) = audit.entries
    assert (record.job_id, record.user_id, record.channel) == (job["id"], "emea.sales", "api")
    assert record.status == "complete" and record.request_type == "document_qa"

    denied = http.get("/audit", headers={"X-Demo-User": "emea.sales"})
    assert denied.status_code == 403
    listed = http.get("/audit", params={"limit": 5}, headers={"X-Demo-User": "finance.admin"})
    assert listed.status_code == 200 and [r["job_id"] for r in listed.json()] == [job["id"]]


async def test_a_crashed_job_is_audited_with_its_error() -> None:
    agent = GatedService(fail=True)
    agent.gate.set()
    audit = MemoryAuditLog()
    manager = JobManager(agent, audit=audit)
    job = manager.submit("one", DEMO_USERS["finance.admin"])
    assert job.task is not None
    await job.task

    (record,) = audit.entries
    assert record.status == "error" and record.error is not None
    assert job.error == "The agent stopped unexpectedly. Please try again."  # users never see it
