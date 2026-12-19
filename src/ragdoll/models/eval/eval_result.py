import math

from pydantic import BaseModel, Field, field_validator


class EvalResult(BaseModel):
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