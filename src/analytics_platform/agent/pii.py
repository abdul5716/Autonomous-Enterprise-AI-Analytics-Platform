"""Personal contact and identity details, removed from tool results and answers."""

import re

from analytics_platform.agent.models import TableData

# Cards are checked first so their digit groups are not mistaken for a phone number.
PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email address": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "card number": re.compile(r"(?<![\d.])(?:\d[ -]?){12,18}\d(?!\d|\.\d)"),
    "national id": re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
    "phone number": re.compile(
        r"(?<![\w.])(?<!\d[\s.-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])"
        r"\d{3,4}[\s.-]\d{3,4}(?![\w.]|[\s.-]\d)"
    ),
}
SENSITIVE_COLUMNS: dict[str, re.Pattern[str]] = {
    "email address": re.compile(r"e-?mail", re.IGNORECASE),
    "phone number": re.compile(r"phone|mobile", re.IGNORECASE),
    "national id": re.compile(r"ssn|national_id|passport", re.IGNORECASE),
    "date of birth": re.compile(r"date_of_birth|birth_date|\bdob\b", re.IGNORECASE),
}
REDACTED = "[removed]"


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def redact_text(text: str) -> tuple[str, set[str]]:
    """Personal contact and identity details replaced with [removed], and what kinds were found."""
    kinds: set[str] = set()
    for kind, pattern in PII_PATTERNS.items():

        def replace(match: re.Match[str], kind: str = kind) -> str:
            if kind == "card number" and not _luhn(re.sub(r"\D", "", match.group(0))):
                return match.group(0)
            kinds.add(kind)
            return REDACTED

        text = pattern.sub(replace, text)
    return text, kinds


def redact_table(table: TableData) -> tuple[TableData, set[str]]:
    kinds: set[str] = set()
    sensitive = {
        i: kind
        for i, column in enumerate(table.columns)
        for kind, pattern in SENSITIVE_COLUMNS.items()
        if pattern.search(column)
    }
    rows = []
    for row in table.rows:
        cells = []
        for i, value in enumerate(row):
            if i in sensitive and value is not None:
                kinds.add(sensitive[i])
                cells.append(REDACTED)
            elif isinstance(value, str):
                clean, found = redact_text(value)
                kinds |= found
                cells.append(clean)
            else:
                cells.append(value)
        rows.append(cells)
    return table.model_copy(update={"rows": rows}), kinds
