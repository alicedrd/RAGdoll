from abc import ABC, abstractmethod
from datetime import datetime
import logging
from typing import Any, override

from pydantic import BaseModel

from ragdologist.core.config import get_settings
from ragdologist.core.exceptions import ToolCallingError
from ragdologist.models.agent.tools import ToolResult
from ragdologist.services.agent.tool_catalog.base_tool import BaseTool
from ragdologist.services.retriever.base_retriever import BaseRetriever
from ragdologist.types import DocumentType

logger = logging.getLogger(__name__)

class IncidentTimelineArgs(BaseModel):
    service: str | None = None
    severity: str | None = None
    metadata_filters: dict[str, Any] | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None

class IncidentTimelineTool(BaseTool):
    def __init__(self, retr: BaseRetriever):
        self._retriever = retr

    @property
    def name(self) -> str:
        return "incident_timeline"

    @property
    def description(self) -> str:
        return (
            "Gathers the incident timeline i.e. application logs emitted between two timestamps."
            "Supports service, severity and other metadata filters."
        )

    @property
    def args_schema(self) -> type[BaseModel]:
        return IncidentTimelineArgs

    def execute(self, args: BaseModel) -> ToolResult:
        if not isinstance(args, IncidentTimelineArgs):
            raise ToolCallingError("incident_timeline args cannot be anything else than IncidentTimelineArgs")
        
        metadata_filters: dict[str, Any] = dict(args.metadata_filters) if args.metadata_filters else {}
        if args.service:
            metadata_filters["service"] = args.service
        if args.severity:
            metadata_filters["severity"] = args.severity
            
        try:
            results = self._retriever.get_incident_timeline(
                metadata_filters=metadata_filters,
                start_time=args.start_time.timestamp() if args.start_time else None,
                end_time=args.end_time.timestamp() if args.end_time else None
            )
            
            return ToolResult(
                success=True,
                name=self.name,
                data=results,
                error=None
            )
        except Exception:
            logger.exception("incident_timeline tool execution failed")
            
            return ToolResult(
                success=False,
                name=self.name,
                data=None,
                error="An error occurred while gathering incident timeline."
            )