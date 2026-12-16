"""Turn the synthesiser's draft into the final answer: numbered sources, tables, charts, report."""

import re
from pathlib import Path

from analytics_platform.agent.models import (
    Answer,
    DraftAnswer,
    Evidence,
    ItemStatus,
    ReportLinks,
    TableData,
    Validation,
)
from analytics_platform.agent.pii import redact_text
from analytics_platform.security import UserContext
from analytics_platform.tools.base import Citation
from analytics_platform.tools.report.models import (
    Report,
    ReportChart,
    ReportSection,
    ReportTable,
    check_report,
)
from analytics_platform.tools.report.render import save_report

# A run of adjacent references such as [S1][S4.2] or [S1, S2], numbered together without repeats.
# S4.2 is the second quoted claim of step S4.
EVIDENCE_REFS = re.compile(r"(?:\[S\w+(?:\.\d+)?(?:\s*,\s*S\w+(?:\.\d+)?)*\])+")
STEP_ID = re.compile(r"S\w+(?:\.\d+)?")
SPACE_BEFORE_PUNCTUATION = re.compile(r"[ \t]+(?=[.,;:!?)])")
REPEATED_SPACES = re.compile(r"(?<=\S)[ \t]{2,}")


def collapse_cumulative_draft(text: str) -> str:
    """Keep the longest line when each line is a longer copy of the one before it.

    Some models write the answer as a series of growing copies of the same paragraph.
    Those copies are one draft, so the last line is the answer. A real multi-paragraph
    answer does not have that shape and is left unchanged.
    """
    kept: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append("")
            continue
        previous = next((i for i in range(len(kept) - 1, -1, -1) if kept[i].strip()), None)
        if previous is not None:
            earlier = kept[previous].strip()
            if stripped.startswith(earlier) and len(stripped) > len(earlier):
                del kept[previous:]
                kept.append(stripped)
                continue
        kept.append(stripped)
    return "\n".join(kept).strip()


def resolve_ref(ref: str, evidence: dict[str, Evidence]) -> tuple[str, list[Citation]] | None:
    """The step and citations behind [S2] or [S2.1]; None if it names nothing that was found."""
    step_id, _, claim = ref.partition(".")
    ev = evidence.get(step_id)
    if ev is None or not ev.found:
        return None
    if not claim:
        return step_id, ev.citations
    match = next((c for c in ev.claims if c.id == ref), None)
    return (step_id, match.citations) if match is not None else None


def cited_refs(text: str) -> list[str]:
    """Every evidence reference in the text, in order, e.g. ["S1", "S2.1"]."""
    return [ref for run in EVIDENCE_REFS.findall(text) for ref in STEP_ID.findall(run)]


class Numbering:
    """Replaces [S1] evidence references with [1][2] numbered sources, in order of first use."""

    def __init__(self, evidence: dict[str, Evidence]) -> None:
        self.evidence = evidence
        self.citations: list[Citation] = []
        self._index: dict[tuple[str, str], int] = {}
        self.cited_steps: list[str] = []
        self.unknown: set[str] = set()

    def apply(self, text: str) -> str:
        text = collapse_cumulative_draft(text)
        text = EVIDENCE_REFS.sub(self._replace, text)
        text = SPACE_BEFORE_PUNCTUATION.sub("", text)
        return REPEATED_SPACES.sub(" ", text).strip()

    def _replace(self, match: re.Match[str]) -> str:
        numbers: list[int] = []
        for ref in STEP_ID.findall(match.group(0)):
            resolved = resolve_ref(ref, self.evidence)
            if resolved is None:
                self.unknown.add(ref)
                continue
            step_id, citations = resolved
            if step_id not in self.cited_steps:
                self.cited_steps.append(step_id)
            for c in citations:
                key = (c.source_type, c.source_id)
                if key not in self._index:
                    self.citations.append(c)
                    self._index[key] = len(self.citations)
                if self._index[key] not in numbers:
                    numbers.append(self._index[key])
        return "".join(f"[{n}]" for n in numbers)


def unmet_gaps(completion: list[ItemStatus]) -> list[str]:
    return [f"Not answered: {i.description} ({i.reason})." for i in completion if not i.met]


def describe_checks(
    validation: Validation | None,
    completion: list[ItemStatus],
    *,
    revisions: int,
    removed: list[str],
) -> list[str]:
    """What validation did, in plain words, for the answer's audit panel."""
    checks = []
    if completion:
        met = sum(i.met for i in completion)
        checks.append(f"{met} of {len(completion)} required parts are answered with evidence.")
    if validation is not None:
        unmatched = sum(1 for i in validation.issues if i.check == "numbers")
        if validation.numbers_checked:
            checks.append(
                f"All {validation.numbers_checked} figures match the evidence."
                if not unmatched
                else f"{unmatched} statement(s) had figures that are not in the evidence."
            )
        if validation.judged:
            flagged = sum(1 for i in validation.issues if i.check == "grounding")
            checks.append(
                f"An independent review flagged {flagged} statement(s)."
                if flagged
                else "An independent review found no unsupported statements."
            )
        elif validation.judge_note:
            checks.append(validation.judge_note)
    if revisions:
        checks.append(f"Rewritten {revisions} time(s) to fix problems found in review.")
    if removed:
        checks.append(f"{len(removed)} unsupported statement(s) removed.")
    return checks


def build_answer(
    draft: DraftAnswer,
    evidence: dict[str, Evidence],
    *,
    completion: list[ItemStatus],
    gaps: list[str],
    assumptions: list[str],
    validation: Validation | None = None,
    removed: list[str] | None = None,
    revisions: int = 0,
) -> Answer:
    removed = removed or []
    numbering = Numbering(evidence)
    text, _ = redact_text(numbering.apply(draft.answer))
    findings = [redact_text(numbering.apply(f))[0] for f in draft.key_findings]
    warnings = [w for ev in evidence.values() for w in ev.warnings]
    warnings += [f'Removed a statement the evidence does not support: "{r}"' for r in removed]
    unmet = unmet_gaps(completion)
    confidence = draft.confidence
    if unmet and removed:
        confidence = "low"
    elif (unmet or removed) and confidence == "high":
        confidence = "medium"
    found = [ev for ev in evidence.values() if ev.found]
    return Answer(
        status="partial" if unmet else "complete",
        text=text,
        key_findings=findings,
        tables=[ev.table for ev in found if ev.table is not None and ev.tool != "chart"],
        charts=[ev.chart for ev in found if ev.chart is not None],
        citations=numbering.citations,
        assumptions=assumptions,
        gaps=list(dict.fromkeys(unmet + gaps)),
        warnings=list(dict.fromkeys(warnings)),
        confidence=confidence,
        checks=describe_checks(validation, completion, revisions=revisions, removed=removed),
    )


def _report_table(table: TableData) -> ReportTable:
    return ReportTable(columns=table.columns, rows=table.rows, caption=table.title)


def build_report(
    draft: DraftAnswer,
    answer: Answer,
    evidence: dict[str, Evidence],
    *,
    question: str,
    user: UserContext,
) -> Report:
    numbering = Numbering(evidence)  # the report numbers only the sources its own text cites

    def show(text: str) -> str:
        return redact_text(numbering.apply(text))[0]

    summary = [show(f) for f in draft.key_findings] or [show(draft.answer)]
    sections = []
    for s in draft.sections:
        paragraphs = [show(p) for p in s.paragraphs]
        shown = [evidence[sid] for sid in s.evidence if sid in evidence and evidence[sid].found]
        chart = next((ev.chart for ev in shown if ev.chart), None)
        table = next((ev.table for ev in shown if ev.table), None)
        sections.append(
            ReportSection(
                heading=s.heading,
                paragraphs=paragraphs,
                table=_report_table(table) if table and not chart else None,
                chart=ReportChart(spec=chart.spec, data=_report_table(chart.data))
                if chart
                else None,
            )
        )
    if not sections:
        sections = [ReportSection(heading="Answer", paragraphs=[show(draft.answer)])]
    return Report(
        title=draft.title or "Analysis report",
        question=question,
        prepared_for=user.display_name,
        executive_summary=summary,
        sections=sections,
        citations=numbering.citations,
        assumptions=answer.assumptions,
        limitations=answer.gaps,
    )


def publish_report(report: Report, artifacts_dir: str) -> tuple[ReportLinks, list[str]]:
    problems = check_report(report)
    files = save_report(report, Path(artifacts_dir))
    links = ReportLinks(report_id=files.report_id, html=str(files.html), pdf=str(files.pdf))
    return links, [f"Report check: {p}" for p in problems]
