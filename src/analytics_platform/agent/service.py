"""Run the agent graph per conversation thread: ask, pause for clarification, resume."""

import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel

from analytics_platform.agent.models import (
    AgentState,
    Answer,
    Budget,
    Evidence,
    Intent,
    PlanStep,
    StepRun,
    TraceEvent,
)
from analytics_platform.security import UserContext

RECURSION_LIMIT = 60


class RunResult(BaseModel):
    thread_id: str
    status: Literal["answered", "needs_clarification"]
    intent: Intent | None = None
    answer: Answer | None = None
    clarifying_question: str | None = None
    plan: list[PlanStep] = []
    runs: dict[str, StepRun] = {}
    evidence: dict[str, Evidence] = {}
    budget: Budget | None = None
    trace: list[TraceEvent] = []


class AgentService:
    def __init__(self, graph: CompiledStateGraph[AgentState, None, AgentState, AgentState]) -> None:
        self.graph = graph

    def _config(self, thread_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}

    def start(self, question: str, user: UserContext, thread_id: str) -> AsyncIterator[TraceEvent]:
        """Trace events as each graph node finishes, for a new question."""
        state: AgentState = {"question": question, "user": user, "clarifications": [], "trace": []}
        return self._stream(state, thread_id)

    def resume(self, thread_id: str, reply: str) -> AsyncIterator[TraceEvent]:
        """Trace events after the user answers the clarifying question."""
        return self._stream(Command(resume=reply), thread_id)

    async def _stream(self, payload: Any, thread_id: str) -> AsyncIterator[TraceEvent]:
        async for chunk in self.graph.astream(
            payload, self._config(thread_id), stream_mode="updates"
        ):
            for update in chunk.values():
                if isinstance(update, dict):
                    for event in update.get("trace") or []:
                        yield event

    async def ask(
        self, question: str, user: UserContext, *, thread_id: str | None = None
    ) -> RunResult:
        thread_id = thread_id or uuid.uuid4().hex
        async for _ in self.start(question, user, thread_id):
            pass
        return await self.result(thread_id)

    async def clarify(self, thread_id: str, reply: str) -> RunResult:
        async for _ in self.resume(thread_id, reply):
            pass
        return await self.result(thread_id)

    async def result(self, thread_id: str) -> RunResult:
        snapshot = await self.graph.aget_state(self._config(thread_id))
        values: dict[str, Any] = snapshot.values
        common: dict[str, Any] = {
            "thread_id": thread_id,
            "intent": values.get("intent"),
            "plan": values.get("plan") or [],
            "runs": values.get("runs") or {},
            "evidence": values.get("evidence") or {},
            "budget": values.get("budget"),
            "trace": values.get("trace") or [],
        }
        if snapshot.interrupts:
            payload = snapshot.interrupts[0].value
            return RunResult(
                status="needs_clarification", clarifying_question=payload["question"], **common
            )
        return RunResult(status="answered", answer=values.get("answer"), **common)
