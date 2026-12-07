from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from analytics_platform.llm.types import LLMResponse


@dataclass
class Usage:
    calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, response: LLMResponse) -> None:
        self.calls += 1
        self.cached_calls += int(response.cached)
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens
        self.cost_usd += response.cost_usd


_active_usage: ContextVar[tuple[Usage, ...]] = ContextVar("llm_usage", default=())


@contextmanager
def track_usage() -> Iterator[Usage]:
    """Collect LLM usage for everything awaited inside the block, isolated per async task.

    Blocks nest: a call counts towards every enclosing block (a step, its request, a CLI run).
    """
    usage = Usage()
    token = _active_usage.set((*_active_usage.get(), usage))
    try:
        yield usage
    finally:
        _active_usage.reset(token)


def record_usage(response: LLMResponse) -> None:
    for usage in _active_usage.get():
        usage.add(response)
