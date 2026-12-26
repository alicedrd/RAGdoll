from pydantic import BaseModel


class RetrievalEvalResult(BaseModel):
    query_id: str
    # {K: Recall@K}
    recalls_at_K: dict[int, float]
    reciprocal_rank: float
    tags: list[str]
