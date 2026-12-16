"""HTTP gateway: start agent jobs, stream their progress (SSE), answer clarifications, get reports.

uv run python -m analytics_platform.api
"""

import json
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from analytics_platform.agent.checkpoint import memory_checkpointer, postgres_checkpointer
from analytics_platform.agent.graph import build_graph
from analytics_platform.agent.service import AgentService
from analytics_platform.agent.toolbox import Toolbox
from analytics_platform.api.jobs import Job, JobError, JobEvent, JobManager, JobView
from analytics_platform.config import Settings, get_settings
from analytics_platform.llm import build_llm
from analytics_platform.observability.audit import (
    AuditLog,
    AuditRecord,
    MemoryAuditLog,
    PostgresAuditLog,
)
from analytics_platform.observability.tracing import setup_tracing
from analytics_platform.security import DEMO_USERS, UserContext


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class ReplyRequest(BaseModel):
    reply: str = Field(min_length=1, max_length=1000)


class UserView(BaseModel):
    user_id: str
    display_name: str
    groups: list[str]
    region_scope: list[str] | None


def current_user(x_demo_user: Annotated[str | None, Header()] = None) -> UserContext:
    """Demo sign-in: the X-Demo-User header names one of the demo users.

    A real deployment would validate an OIDC token here and map its groups and regions to a
    UserContext; everything downstream already enforces permissions from that context.
    """
    user = DEMO_USERS.get(x_demo_user or "")
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            f"Set the X-Demo-User header to one of: {', '.join(sorted(DEMO_USERS))}.",
        )
    return user


User = Annotated[UserContext, Depends(current_user)]


def sse(event: JobEvent | None) -> str:
    if event is None:
        return ": keep-alive\n\n"
    return f"id: {event.id}\nevent: {event.type}\ndata: {json.dumps(event.data)}\n\n"


async def _build_service(settings: Settings, stack: AsyncExitStack) -> AgentService:
    checkpointer = (
        memory_checkpointer()
        if settings.api_checkpointer == "memory"
        else await stack.enter_async_context(postgres_checkpointer(settings))
    )
    toolbox = Toolbox.build(build_llm(settings), settings)
    return AgentService(build_graph(toolbox, checkpointer))


async def _build_audit(settings: Settings) -> AuditLog:
    if settings.audit_log == "memory":
        return MemoryAuditLog()
    log = PostgresAuditLog(settings.postgres_dsn())
    await log.setup()
    return log


def create_app(
    settings: Settings | None = None,
    service: AgentService | None = None,
    audit: AuditLog | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_tracing(settings)
        async with AsyncExitStack() as stack:
            agent = service or await _build_service(settings, stack)
            app.state.audit = audit or await _build_audit(settings)
            app.state.jobs = JobManager(
                agent,
                max_concurrent=settings.api_max_concurrent_jobs,
                max_jobs=settings.api_max_jobs,
                audit=app.state.audit,
            )
            yield
            await app.state.jobs.shutdown()

    app = FastAPI(
        title="Nimbus Analytics Agent API",
        description="Evidence-backed answers over company data, documents and the web.",
        version="0.1.0",
        lifespan=lifespan,
    )

    def jobs(request: Request) -> JobManager:
        manager: JobManager = request.app.state.jobs
        return manager

    Jobs = Annotated[JobManager, Depends(jobs)]

    def owned_job(job_id: str, user: User, manager: Jobs) -> Job:
        job = manager.get(job_id, user)
        if job is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No such job.")
        return job

    OwnedJob = Annotated[Job, Depends(owned_job)]

    @app.get("/health")
    def health(manager: Jobs) -> dict[str, object]:
        return {
            "status": "ok",
            "llm_provider": settings.llm_provider,
            "active_jobs": manager.active,
        }

    @app.get("/users")
    def users() -> list[UserView]:
        return [
            UserView(
                user_id=u.user_id,
                display_name=u.display_name,
                groups=u.groups,
                region_scope=u.region_scope,
            )
            for u in DEMO_USERS.values()
        ]

    @app.post("/jobs", status_code=status.HTTP_202_ACCEPTED)
    async def submit(body: AskRequest, user: User, manager: Jobs) -> JobView:
        return manager.submit(body.question.strip(), user).view()

    @app.get("/jobs")
    def list_jobs(user: User, manager: Jobs) -> list[JobView]:
        return [j.view().model_copy(update={"result": None}) for j in manager.list(user)]

    @app.get("/jobs/{job_id}")
    def get_job(job: OwnedJob) -> JobView:
        return job.view()

    @app.post("/jobs/{job_id}/reply", status_code=status.HTTP_202_ACCEPTED)
    async def reply(body: ReplyRequest, job: OwnedJob, manager: Jobs) -> JobView:
        try:
            return manager.reply(job, body.reply.strip()).view()
        except JobError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc

    @app.get("/jobs/{job_id}/events")
    async def events(
        job: OwnedJob,
        manager: Jobs,
        after: int = 0,
        last_event_id: Annotated[int | None, Header()] = None,
    ) -> StreamingResponse:
        """Progress as server-sent events: status, trace, result and error.

        Reconnecting with Last-Event-ID (or ?after=) resumes without repeating events. The
        stream ends when the job finishes or pauses for a clarifying question.
        """
        start = last_event_id if last_event_id is not None else after

        async def stream() -> AsyncIterator[str]:
            async for event in manager.events(
                job, after=start, heartbeat_s=settings.api_heartbeat_s
            ):
                yield sse(event)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/audit")
    async def audit_log(
        request: Request, user: User, limit: Annotated[int, Query(ge=1, le=500)] = 50
    ) -> list[AuditRecord]:
        """Recent agent runs across all users; leadership only."""
        if "leadership" not in user.groups:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "The audit log is for leadership.")
        log: AuditLog = request.app.state.audit
        return await log.recent(limit)

    @app.get("/jobs/{job_id}/report.{fmt}")
    def report(job: OwnedJob, fmt: Literal["html", "pdf"]) -> FileResponse:
        links = job.result.answer.report if job.result and job.result.answer else None
        if links is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "This job has no report.")
        path = Path(links.html if fmt == "html" else links.pdf).resolve()
        if not path.is_relative_to(Path(settings.artifacts_dir).resolve()) or not path.is_file():
            raise HTTPException(status.HTTP_404_NOT_FOUND, "The report file is missing.")
        return FileResponse(
            path,
            media_type="text/html" if fmt == "html" else "application/pdf",
            filename=f"report-{links.report_id}.{fmt}",
        )

    return app
