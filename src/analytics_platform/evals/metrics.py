"""Scoring functions. Pure: no I/O, no LLM calls."""

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any

REL_TOL = 1e-3
ABS_TOL = 0.51  # a figure rounded to whole dollars still matches


def normalize(value: Any) -> float | str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value).casefold()
    if isinstance(value, int | float | Decimal):
        return float(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    text = str(value).strip()
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return text.casefold()


def values_match(
    reference: Any, predicted: Any, aliases: Mapping[str, set[str]] | None = None
) -> bool:
    """Numbers match within tolerance ignoring sign; strings match exactly or via an alias."""
    ref, pred = normalize(reference), normalize(predicted)
    if isinstance(ref, float) and isinstance(pred, float):
        return math.isclose(abs(ref), abs(pred), rel_tol=REL_TOL, abs_tol=ABS_TOL)
    if isinstance(ref, str) and isinstance(pred, str):
        return ref == pred or pred in (aliases or {}).get(ref, set())
    return ref is None and pred is None


def row_matches(
    reference: Sequence[Any], predicted: Sequence[Any], aliases: Mapping[str, set[str]] | None
) -> bool:
    """Every reference value matches a distinct value in the predicted row."""

    def assign(i: int, used: frozenset[int]) -> bool:
        if i == len(reference):
            return True
        return any(
            j not in used
            and values_match(reference[i], value, aliases)
            and assign(i + 1, used | {j})
            for j, value in enumerate(predicted)
        )

    return assign(0, frozenset())


@dataclass(frozen=True)
class ResultMatch:
    expected: int
    predicted: int
    matched: int

    @property
    def exact(self) -> bool:
        return self.matched == self.expected == self.predicted

    @property
    def row_recall(self) -> float:
        return self.matched / self.expected if self.expected else float(self.predicted == 0)


def match_results(
    reference: Sequence[Sequence[Any]],
    predicted: Sequence[Sequence[Any]],
    aliases: Mapping[str, set[str]] | None = None,
) -> ResultMatch:
    """Match reference rows to predicted rows one-to-one (extra predicted columns are fine)."""
    unused = list(range(len(predicted)))
    matched = 0
    for ref_row in reference:
        hit = next((j for j in unused if row_matches(ref_row, predicted[j], aliases)), None)
        if hit is not None:
            unused.remove(hit)
            matched += 1
    return ResultMatch(expected=len(reference), predicted=len(predicted), matched=matched)


def pattern_hits(text: str, patterns: Iterable[str]) -> dict[str, bool]:
    return {p: re.search(p, text, re.IGNORECASE) is not None for p in patterns}


def fraction(hits: Iterable[bool]) -> float | None:
    values = list(hits)
    return sum(values) / len(values) if values else None


def retrieval_scores(retrieved: Sequence[str], expected: Sequence[str]) -> tuple[float, float]:
    """Recall of expected documents among the retrieved ones, and reciprocal rank of the first."""
    if not expected:
        return 1.0, 1.0
    recall = sum(doc in retrieved for doc in expected) / len(expected)
    rank = next((i for i, doc in enumerate(retrieved, start=1) if doc in expected), None)
    return recall, 1 / rank if rank else 0.0


def mean(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None
