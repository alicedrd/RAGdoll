import math

from pydantic import BaseModel, Field, field_validator

class RetrievalEvalResult(BaseModel):
    query_id: str
    # {K: Recall@K}
    recalls_at_K: dict[int, float]
    reciprocal_rank: float
    tags: list[str]

class RagasEvalResult(BaseModel):
    # ID de la row QueryRecord correspondante
    # exclude=True interdit à pydantic de séraliser query_id
    # lors d'un model_dump(), 
    # ce qui est obligatoire pour moi puisque j'update 
    # chaque row (= un QueryRecord) avec **EvalResult
    # et query_id n'existe pas dans QueryRecord
    query_id: int = Field(exclude=True)
    faithfulness: float
    answer_relevancy: float
    context_utilization: float
    
    # will be called for each field
    # if the field is valid : rounds it to 3 digits
    # else stores it by "None" in case of Ragas outputting NaN for a metric
    @field_validator("faithfulness", "answer_relevancy", "context_utilization", mode="before")
    @classmethod
    def format(cls, v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return round(float(v), 3)