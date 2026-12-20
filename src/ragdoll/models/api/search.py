from pydantic import BaseModel
from datetime import datetime

class SearchRequest(BaseModel):
    query: str
    top_k: int = 3

class SearchResElement(BaseModel):
    extract: str
    doc_id: str | None = None
    record_id: str | None = None
    doc_name: str | None = None
    created_at: datetime | None = None
