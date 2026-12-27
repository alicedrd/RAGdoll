from datetime import UTC, datetime

from pydantic import BaseModel, Field, computed_field, field_validator

from ragdologist.models.timestamp_input import TimestampInput
from ragdologist.types import DocumentType, JsonValue


class SearchRequest(BaseModel):
    query: str
    top_k: int = 3
    metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None
    start_time: TimestampInput = None
    end_time: TimestampInput = None

class SearchResElement(BaseModel):
    extract: str
    doc_id: str
    record_id: str
    doc_name: str | None = None
    doc_type: DocumentType
    created_at: datetime | None = None
    timestamp: float | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    
    # for pretty timestamp serializing
    @computed_field
    @property
    def timestamp_iso(self) -> str | None:
        if self.timestamp is None:
            return None
        return datetime.fromtimestamp(self.timestamp, tz=UTC).isoformat()
