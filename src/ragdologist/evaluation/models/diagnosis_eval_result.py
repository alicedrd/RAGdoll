import math
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class FindingStatus(StrEnum):
    COVERED = "covered"
    PARTIAL = "partial"
    MISSING = "missing"


class FindingVerdict(BaseModel):
    finding: str
    status: FindingStatus
    reason: str


class DiagnosisEvalResult(BaseModel):
    query_id: int | None = Field(default=None, exclude=True)

    # ragas metrics
    faithfulness: float | None = None
    factual_correctness: float | None = None

    # structured per-finding coverage judge
    finding_coverage: float | None = None
    finding_verdicts: list[FindingVerdict] | None = None

    # deterministic checks with respect to golden dataset (optional)
    evidence_recall: float | None = None
    insufficient_evidence_match: bool | None = None
    affected_services_precision: float | None = None
    affected_services_recall: float | None = None

    @field_validator(
        "faithfulness",
        "finding_coverage",
        "evidence_recall",
        "affected_services_precision",
        "affected_services_recall",
        mode="before",
    )
    @classmethod
    def format(cls, v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return round(float(v), 3)
