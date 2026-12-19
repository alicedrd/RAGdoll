from pydantic import BaseModel

from ragdoll.models.logs.log_parsing import EventParsingError


class AddLogsResponse(BaseModel):
    doc_id: str | None = None
    accepted: int
    rejected: int
    errors: list[EventParsingError]