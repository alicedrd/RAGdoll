from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator

from ragdologist.core.config import get_settings
from ragdologist.models.timestamp_input import TimestampInput
from ragdologist.types import JsonValue


class DiagnosisRequest(BaseModel):
    question: str = Field(
        ...,
        min_length = 3,
        max_length = get_settings().chat_query_max_length,
        description = "The question you want to ask the RAG",
        examples = ["What did the payment stopped working on december 14 ?"]
    )
    top_k: int = Field(
        default = 3,
        ge = 1, # min. 1,
        le = 15, # max. 15
        description = "Number of chunks of contexts to use to answer the question"
    )
    metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None
    start_time: TimestampInput = None
    end_time: TimestampInput = None
    

class DiagnosisConfidence(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class _IncidentDiagnosisBase(BaseModel):
    summary: str
    affected_services: list[str]
    observations: list[str]
    suspected_causes: list[str]
    confidence: DiagnosisConfidence
    insufficient_evidence: bool

class RawLLMIncidentDiagnosis(_IncidentDiagnosisBase):
    evidence_indices: list[int]

class IncidentDiagnosis(_IncidentDiagnosisBase):
    evidences: list[str]