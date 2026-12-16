"""Golden datasets (evals/datasets/*.yaml), validated on load so a typo fails loudly."""

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from analytics_platform.agent.models import OutputFormat, RequestType
from analytics_platform.security import DEMO_USERS

Suite = Literal["routing", "sql", "documents", "agent"]
SUITES: tuple[Suite, ...] = ("routing", "sql", "documents", "agent")


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    user: str = "finance.admin"
    notes: str | None = None

    @field_validator("user")
    @classmethod
    def _known_user(cls, value: str) -> str:
        if value not in DEMO_USERS:
            raise ValueError(f"unknown demo user {value!r}")
        return value


def _as_list(value: object) -> object:
    return [value] if isinstance(value, str) else value


def _compiled(patterns: list[str]) -> list[str]:
    for pattern in patterns:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    return patterns


class RoutingItem(Item):
    request_type: list[RequestType]
    output_format: OutputFormat | None = None
    clarify: bool = False

    _types = field_validator("request_type", mode="before")(_as_list)


class SQLItem(Item):
    reference_sql: str


class DocumentItem(Item):
    queries: list[str] = []  # search phrases, as the planner writes them; else the question
    expect_docs: list[str] = []
    forbidden_docs: list[str] = []
    facts: list[str] = []
    must_not: list[str] = []
    answerable: bool | None = None

    _patterns = field_validator("facts", "must_not")(_compiled)

    @property
    def expects_answer(self) -> bool | None:
        """Facts imply an answer is expected; otherwise only an explicit answerable counts."""
        return True if self.facts and self.answerable is None else self.answerable


class AgentItem(Item):
    request_type: list[RequestType]
    status: list[Literal["complete", "partial", "failed", "refused"]]
    facts: list[str] = []
    must_not: list[str] = []
    expect_sources: list[str] = []
    min_citations: int = 0
    rubric: bool = False
    clarify_reply: str | None = None

    _types = field_validator("request_type", mode="before")(_as_list)
    _patterns = field_validator("facts", "must_not")(_compiled)


ITEM_TYPES: dict[Suite, type[Item]] = {
    "routing": RoutingItem,
    "sql": SQLItem,
    "documents": DocumentItem,
    "agent": AgentItem,
}


def load(suite: Suite, root: Path | str = "evals/datasets") -> list[Item]:
    raw = yaml.safe_load((Path(root) / f"{suite}.yaml").read_text())
    items = [ITEM_TYPES[suite].model_validate(entry) for entry in raw["items"]]
    ids = [item.id for item in items]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"Duplicate item ids in {suite}.yaml: {duplicates}")
    return items
