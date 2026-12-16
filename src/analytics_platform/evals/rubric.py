"""Report rubric: a judge model grades a final answer on four 1-5 criteria."""

from pydantic import BaseModel, Field

from analytics_platform.llm import BaseLLM, Message, ModelTier

CRITERIA = ("accuracy", "completeness", "citations", "clarity")

RUBRIC_SYSTEM = """\
You grade answers from the analytics assistant of Nimbus Analytics, a B2B CRM software company.
Grade the answer to the user's question on each criterion from 1 (poor) to 5 (excellent):
- accuracy: claims are consistent with the cited evidence and the reference notes; figures are
  not invented; causes are not overstated.
- completeness: every part of the question is answered, or the gap is stated plainly.
- citations: factual claims carry citations, and the sources listed fit the claims.
- clarity: a business reader gets the answer quickly; well structured, no filler.
Reference notes (what a correct answer should contain): {reference}
Be strict: 5 means you would send it to an executive unchanged. Give a one-sentence rationale."""


class RubricGrade(BaseModel):
    accuracy: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    citations: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    rationale: str

    @property
    def mean(self) -> float:
        scores: list[int] = [getattr(self, c) for c in CRITERIA]
        return sum(scores) / len(scores)


async def grade(
    llm: BaseLLM, question: str, answer: str, sources: list[str], reference: str
) -> RubricGrade:
    messages: list[Message] = [
        {"role": "system", "content": RUBRIC_SYSTEM.format(reference=reference or "none")},
        {
            "role": "user",
            "content": f"Question: {question}\n\nAnswer:\n{answer}\n\nSources cited:\n"
            + ("\n".join(f"- {s}" for s in sources) or "none"),
        },
    ]
    return await llm.structured(messages, RubricGrade, tier=ModelTier.JUDGE)
