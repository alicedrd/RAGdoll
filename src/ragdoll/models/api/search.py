from pydantic import BaseModel
from datetime import datetime

class SearchRequest(BaseModel):
    query: str
    top_k: int = 3

class SearchResElement(BaseModel):
    extract: str
    doc_id: str
    record_id: str
    doc_name: str | None = None
    created_at: datetime | None = None
