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
    timestamp: datetime
    service: str
    severity: LogSeverity
    message: str
    # la default factory renverra dict() = {}
    metadata: dict[str, Any] = Field(default_factory=dict)
    