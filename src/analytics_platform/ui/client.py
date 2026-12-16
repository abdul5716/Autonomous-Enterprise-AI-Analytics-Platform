"""HTTP client for the agent API, used by the Streamlit app. Talks to the API only over HTTP."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class ServerEvent:
    id: int | None
    type: str
    data: dict[str, Any]


def parse_sse(lines: Iterable[str]) -> Iterator[ServerEvent]:
    """Server-sent events from a stream of lines; comments (keep-alives) are skipped."""
    event_id: int | None = None
    kind, data = "message", list[str]()
    for line in lines:
        if not line:
            if data:
                yield ServerEvent(event_id, kind, json.loads("\n".join(data)))
            event_id, kind, data = None, "message", []
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if name == "id":
            event_id = int(value)
        elif name == "event":
            kind = value
        elif name == "data":
            data.append(value)
    if data:
        yield ServerEvent(event_id, kind, json.loads("\n".join(data)))


class ApiClient:
    def __init__(
        self,
        base_url: str,
        user_id: str,
        *,
        client: httpx.Client | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.user_id = user_id
        self._http = client or httpx.Client(base_url=base_url, timeout=timeout_s)

    @property
    def _headers(self) -> dict[str, str]:
        return {"X-Demo-User": self.user_id}

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._http.request(method, path, headers=self._headers, **kwargs)
        response.raise_for_status()
        return response.json()

    def health(self) -> dict[str, Any]:
        result: dict[str, Any] = self._json("GET", "/health")
        return result

    def users(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._json("GET", "/users")
        return result

    def submit(self, question: str) -> dict[str, Any]:
        result: dict[str, Any] = self._json("POST", "/jobs", json={"question": question})
        return result

    def reply(self, job_id: str, reply: str) -> dict[str, Any]:
        result: dict[str, Any] = self._json("POST", f"/jobs/{job_id}/reply", json={"reply": reply})
        return result

    def job(self, job_id: str) -> dict[str, Any]:
        result: dict[str, Any] = self._json("GET", f"/jobs/{job_id}")
        return result

    def events(self, job_id: str, *, after: int = 0) -> Iterator[ServerEvent]:
        """Follow a job's progress until it finishes or pauses for a clarifying question."""
        with self._http.stream(
            "GET",
            f"/jobs/{job_id}/events",
            params={"after": after},
            headers=self._headers,
            timeout=httpx.Timeout(10.0, read=None),
        ) as response:
            response.raise_for_status()
            yield from parse_sse(response.iter_lines())

    def report(self, job_id: str, fmt: str) -> bytes:
        response = self._http.get(f"/jobs/{job_id}/report.{fmt}", headers=self._headers)
        response.raise_for_status()
        return response.content
