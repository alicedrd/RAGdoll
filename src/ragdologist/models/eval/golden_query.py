
from datetime import datetime

from pydantic import BaseModel

from ragdologist.types import JsonValue


class GoldenLogsQuery(BaseModel):
    query_id: str
    query: str
    metadata_filters: dict[str, JsonValue] | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    relevant_record_ids: list[str]
    ground_truth: str
    tags: list[str]
