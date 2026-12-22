from pydantic import BaseModel, computed_field
from datetime import UTC, datetime

class SearchRequest(BaseModel):
    query: str
    top_k: int = 3

class SearchResElement(BaseModel):
    extract: str
    doc_id: str
    record_id: str
    doc_name: str | None = None
    created_at: datetime | None = None
    timestamp: float | None = None
    
    # for pretty timestamp serializing
    @computed_field
    @property
    def timestamp_iso(self) -> str | None:
        if self.timestamp is None:
            return None
        return datetime.fromtimestamp(self.timestamp, tz=UTC).isoformat()
