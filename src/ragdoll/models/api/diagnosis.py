from enum import StrEnum

from pydantic import BaseModel


class DiagnosisConfidence(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class IncidentDiagnosis(BaseModel):
    summary: str
    affected_services: list[str]
    observations: list[str]
    suspected_causes: list[str]
    evidence_ids: list[str]
    confidence: DiagnosisConfidence
    insufficient_evidence: bool