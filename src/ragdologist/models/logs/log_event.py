from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

class LogSeverity(StrEnum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"

class LogEvent(BaseModel):
    timestamp: datetime | None = None
    service: str | None = None
    severity: LogSeverity | None = None
    message: str
    # la default factory renverra dict() = {}
    metadata: dict[str, Any] = Field(default_factory=dict)
    