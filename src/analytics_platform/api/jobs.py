"""Agent runs as background jobs, with an event log that progress streams replay and follow."""

import asyncio
import contextlib
import logging
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel

from analytics_platform.agent.models import TraceEvent
from analytics_platform.agent.service import AgentService, RunResult
from analytics_platform.observability.audit import AuditLog, audit_record
from analytics_platform.security import UserContext

logger = logging.getLogger(__name__)

JobStatus = Literal["queued", "running", "needs_clarification", "done", "failed"]
EventType = Literal["status", "trace", "result", "error"]
# A progress stream ends at these; a clarification reply starts the job running again.
PAUSED_OR_FINISHED: frozenset[str] = frozenset({"needs_clarification", "done", "failed"})


class JobEvent(BaseModel):
    id: int
    type: EventType
    data: dict[str, Any]


class JobView(BaseModel):
    id: str
    status: JobStatus
    question: str
    user_id: str
    thread_id: str
    created_at: datetime
    updated_at: datetime
    clarifying_question: str | None = None
    error: str | None = None
    result: RunResult | None = None


@dataclass
class Job:
    id: str
    question: str
    user: UserContext
    thread_id: str
    status: JobStatus = "queued"
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    events: list[JobEvent] = field(default_factory=list)
    result: RunResult | None = None
    error: str | None = None
    task: asyncio.Task[None] | None = None
    changed: asyncio.Condition = field(default_factory=asyncio.Condition)

    def view(self) -> JobView:
        return JobView(
            id=self.id,
            status=self.status,
            question=self.question,
            user_id=self.user.user_id,
            thread_id=self.thread_id,
            created_at=self.created_at,
            updated_at=self.updated_at,
            clarifying_question=self.result.clarifying_question if self.result else None,
            error=self.error,
            result=self.result,
        )


class JobError(Exception):
    """A request that conflicts with the job's state, e.g. replying when nothing was asked."""


class JobManager:
    """Runs agent jobs in the background, at most `max_concurrent` at a time.

    Jobs live in memory; the agent's own state is checkpointed in Postgres, so a paused
    conversation survives a restart of the agent even though its job record does not.
    """

    def __init__(
        self,
        service: AgentService,
        *,
        max_concurrent: int = 2,
        max_jobs: int = 200,
        audit: AuditLog | None = None,
    ) -> None:
        self.service = service
        self.audit = audit
        self.max_jobs = max_jobs
        self._slots = asyncio.Semaphore(max_concurrent)
        self._jobs: OrderedDict[str, Job] = OrderedDict()

    def submit(self, question: str, user: UserContext) -> Job:
        job = Job(id=uuid.uuid4().hex, question=question, user=user, thread_id=uuid.uuid4().hex)
        self._jobs[job.id] = job
        self._evict()
        job.task = asyncio.create_task(
            self._run(job, lambda: self.service.start(question, user, job.thread_id))
        )
        return job

    def reply(self, job: Job, reply: str) -> Job:
        if job.status != "needs_clarification":
            raise JobError(f"Job {job.id} is {job.status}, not waiting for a reply.")
        job.status = "queued"
        job.task = asyncio.create_task(
            self._run(job, lambda: self.service.resume(job.thread_id, reply))
        )
        return job

    def get(self, job_id: str, user: UserContext) -> Job | None:
        """The job, only for the user who started it."""
        job = self._jobs.get(job_id)
        return job if job is not None and job.user.user_id == user.user_id else None

    def list(self, user: UserContext) -> list[Job]:
        return [j for j in reversed(self._jobs.values()) if j.user.user_id == user.user_id]

    @property
    def active(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))

    async def events(
        self, job: Job, *, after: int = 0, heartbeat_s: float = 15.0
    ) -> AsyncIterator[JobEvent | None]:
        """Events after `after`, then new ones as they happen; None is a keep-alive tick.

        Ends once the job is paused for clarification, finished or failed and every event
        has been sent.
        """
        sent = after
        while True:
            async with job.changed:
                if len(job.events) <= sent and job.status not in PAUSED_OR_FINISHED:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(job.changed.wait(), heartbeat_s)
                pending = job.events[sent:]
                finished = job.status in PAUSED_OR_FINISHED
            for event in pending:
                sent = event.id
                yield event
            if finished and len(job.events) <= sent:
                return
            if not pending:
                yield None

    async def shutdown(self) -> None:
        tasks = [j.task for j in self._jobs.values() if j.task is not None and not j.task.done()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _run(self, job: Job, stream: Callable[[], AsyncIterator[TraceEvent]]) -> None:
        await self._publish(job, "status", {"status": "queued"}, status="queued")
        try:
            async with self._slots:
                await self._publish(job, "status", {"status": "running"}, status="running")
                async for event in stream():
                    await self._publish(job, "trace", event.model_dump(mode="json"))
                result = await self.service.result(job.thread_id)
        except asyncio.CancelledError:
            await self._fail(job, "The job was cancelled because the server stopped.")
            raise
        except Exception as exc:
            logger.exception("Job %s failed", job.id)
            await self._fail(job, "The agent stopped unexpectedly. Please try again.")
            await self._audit(job, None, error=f"{type(exc).__name__}: {exc}")
            return
        job.result = result
        status: JobStatus = (
            "needs_clarification" if result.status == "needs_clarification" else "done"
        )
        await self._publish(job, "result", result.model_dump(mode="json"))
        await self._publish(
            job,
            "status",
            {"status": status, "clarifying_question": result.clarifying_question},
            status=status,
        )
        if status == "done":
            await self._audit(job, result)

    async def _audit(self, job: Job, result: RunResult | None, error: str | None = None) -> None:
        if self.audit is None:
            return
        duration = (datetime.now(UTC) - job.created_at).total_seconds()
        await self.audit.record(
            audit_record(result, user=job.user, question=job.question, channel="api",
                         duration_s=duration, job_id=job.id, error=error)
        )  # fmt: skip

    async def _fail(self, job: Job, message: str) -> None:
        job.error = message
        await self._publish(job, "error", {"message": message})
        await self._publish(job, "status", {"status": "failed"}, status="failed")

    async def _publish(
        self, job: Job, kind: EventType, data: dict[str, Any], *, status: JobStatus | None = None
    ) -> None:
        async with job.changed:
            job.events.append(JobEvent(id=len(job.events) + 1, type=kind, data=data))
            if status is not None:
                job.status = status
            job.updated_at = datetime.now(UTC)
            job.changed.notify_all()

    def _evict(self) -> None:
        """Forget the oldest finished jobs beyond `max_jobs`; running jobs are never dropped."""
        finished = [j.id for j in self._jobs.values() if j.status in ("done", "failed")]
        for job_id in finished[: max(0, len(self._jobs) - self.max_jobs)]:
            del self._jobs[job_id]
