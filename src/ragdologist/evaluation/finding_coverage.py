from pydantic import BaseModel, Field

from ragdologist.evaluation.models.diagnosis_eval_result import (
    FindingStatus,
    FindingVerdict,
)
from ragdologist.models.api.llm_context import BuiltContext
from ragdologist.services.generator_llm.base_generator import BaseGenerator

_STATUS_SCORE: dict[FindingStatus, float] = {
    FindingStatus.COVERED: 1.0,
    FindingStatus.PARTIAL: 0.5,
    FindingStatus.MISSING: 0.0,
}

_SYSTEM_PROMPT = """You are a strict, fair incident-diagnosis evaluator.

Given a generated diagnosis (`summary` + `observations`) and a numbered list of expected atomic findings, judge whether EACH expected finding is supported by the generated diagnosis.

Rules:
- Return EXACTLY one verdict per expected finding, preserving the original finding text.
- `covered`: the diagnosis clearly states the same fact (paraphrases are fine; exact wording is not required).
- `partial`: the diagnosis captures part of the fact (e.g., mentions the issue or version but misses a key detail like an exact error code or number).
- `missing`: the diagnosis omits or contradicts the fact.
- Provide a concise 1-sentence `reason` citing what was present or missing.
- Do NOT judge extra true facts not in the expected list; only evaluate coverage of the expected findings.
"""


class FindingCoverageDraft(BaseModel):
    verdicts: list[FindingVerdict] = Field(..., min_length=1)


def compute_finding_coverage(verdicts: list[FindingVerdict]) -> float | None:
    if not verdicts:
        return None
    total = sum(_STATUS_SCORE[v.status] for v in verdicts)
    return round(total / len(verdicts), 3)


def evaluate_finding_coverage(
    generator: BaseGenerator,
    *,
    question: str,
    factual_diagnosis_text: str,
    expected_findings: list[str],
) -> tuple[float | None, list[FindingVerdict]]:
    """Score each expected atomic finding individually using structured LLM output."""
    if not expected_findings or not factual_diagnosis_text.strip():
        return None, []

    findings_block = "\n".join(
        f"{idx}. {finding}" for idx, finding in enumerate(expected_findings, start=1)
    )
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Generated diagnosis (summary + observations):\n{factual_diagnosis_text}\n\n"
        f"Expected findings ({len(expected_findings)}):\n{findings_block}"
    )
    context = BuiltContext(
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        used_results=[],
        token_count=0,
    )
    draft = generator.generate_structured(
        context,
        FindingCoverageDraft,
        temperature=0.0,
    )
    score = compute_finding_coverage(draft.verdicts)
    return score, draft.verdicts
