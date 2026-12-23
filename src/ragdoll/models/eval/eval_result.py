import math

from pydantic import BaseModel, Field, field_validator

class RetrievalEvalResult(BaseModel):
    query_id: str
    # {K: Recall@K}
    recalls_at_K: dict[int, float]
    reciprocal_rank: float
    tags: list[str]

class TextQueryEvalResult(BaseModel):
    # ID de la row QueryRecord correspondante
    # exclude=True interdit à pydantic de séraliser query_id
    # lors d'un model_dump(), 
    # ce qui est obligatoire pour moi puisque j'update 
    # chaque row (= un QueryRecord) avec **EvalResult
    # et query_id n'existe pas dans QueryRecord
    query_id: int | None = Field(default=None,exclude=True)
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_utilization: float | None = None
    context_recall: float | None = None
    
    # will be called for each field
    # if the field is valid : rounds it to 3 digits
    # else stores it by "None" in case of Ragas outputting NaN for a metric
    @field_validator("faithfulness", "answer_relevancy", "context_utilization", mode="before")
    @classmethod
    def format(cls, v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return round(float(v), 3)
    
class DiagnosisEvalResult(BaseModel):
    query_id: int | None = Field(default=None, exclude=True)

    # ragas metrics
    faithfulness: float | None = None
    factual_correctness: float | None = None

    # deterministic checks of internal coherence
    confidence_coherent: bool
    evidences_in_context: bool

    # deterministic checks with respect to golden dataset (optional)
    insufficient_evidence_match: bool | None = None
    confidence_match: bool | None = None
    affected_services_precision: float | None = None
    affected_services_recall: float | None = None

    @field_validator(
        "faithfulness",
        "affected_services_precision",
        "affected_services_recall",
        mode="before",
    )
    @classmethod
    def format(cls, v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return round(float(v), 3)