from datetime import date
from decimal import Decimal

import pytest

from analytics_platform.evals.metrics import (
    fraction,
    match_results,
    mean,
    pattern_hits,
    retrieval_scores,
    values_match,
)

ALIASES = {"emea": {"europe, middle east and africa"}}


@pytest.mark.parametrize(
    ("reference", "predicted"),
    [
        (10723489.97, 10723490),  # rounded to dollars
        (Decimal("251290.88"), -251290.88),  # refunds may be reported as negative amounts
        (406, "406"),
        (1_000_000, "1,000,000"),
        ("EMEA", "emea "),
        ("EMEA", "Europe, Middle East and Africa"),
        (date(2026, 7, 1), "2026-07-01"),
        (None, None),
    ],
)
def test_values_match(reference: object, predicted: object) -> None:
    assert values_match(reference, predicted, ALIASES)


@pytest.mark.parametrize(
    ("reference", "predicted"),
    [(10723489.97, 10823489.97), ("EMEA", "APAC"), (5, None), ("2026-06", 2026.06)],
)
def test_values_differ(reference: object, predicted: object) -> None:
    assert not values_match(reference, predicted, ALIASES)


def test_results_match_regardless_of_row_and_column_order_and_extra_columns() -> None:
    reference = [("EMEA", 10723489.97), ("APAC", 4266650.42)]
    predicted = [
        [4266650.42, 6463663.78, "Asia Pacific", "APAC"],  # extra previous-period columns
        [10723489.97, 15042215.62, "Europe, Middle East and Africa", "EMEA"],
    ]
    match = match_results(reference, predicted, ALIASES)
    assert match.exact and match.row_recall == 1.0


def test_each_predicted_row_matches_one_reference_row() -> None:
    reference = [("A", 1.0), ("A", 1.0)]
    match = match_results(reference, [["A", 1.0]])
    assert (match.matched, match.exact, match.row_recall) == (1, False, 0.5)


def test_extra_rows_make_a_result_inexact() -> None:
    match = match_results([("EMEA", 1.0)], [["EMEA", 1.0], ["APAC", 2.0]])
    assert match.row_recall == 1.0 and not match.exact


def test_a_value_cannot_satisfy_two_reference_columns() -> None:
    # Both reference values are 5, but the predicted row holds only one 5.
    assert not match_results([(5, 5)], [[5, 7]]).exact


def test_pattern_hits_are_case_insensitive_regexes() -> None:
    hits = pattern_hits("Refunds above $50,000 need the VP of Finance.", [r"vp of finance", r"CFO"])
    assert hits == {"vp of finance": True, "CFO": False}


def test_retrieval_scores() -> None:
    assert retrieval_scores(["A", "B", "C"], ["B", "D"]) == (0.5, 0.5)
    assert retrieval_scores(["A"], ["Z"]) == (0.0, 0.0)
    assert retrieval_scores([], []) == (1.0, 1.0)


def test_fraction_and_mean_ignore_missing() -> None:
    assert fraction([True, False, True, True]) == 0.75
    assert fraction([]) is None
    assert mean([1.0, None, 0.0]) == 0.5
    assert mean([None]) is None
