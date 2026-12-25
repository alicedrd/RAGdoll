import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, override

from pydantic import BaseModel

from ragdoll.core.config import get_settings
from ragdoll.core.exceptions import ToolCallingError
from ragdoll.models.agent.tools import ToolResult
from ragdoll.services.agent.tool_catalog.base_tool import BaseTool
from ragdoll.services.rag import RagEngine
from ragdoll.types import DocumentType

logger = logging.getLogger(__name__)

class SearchLogsArgs(BaseModel):
    query: str
    service: str | None = None
    severity: str | None = None
    metadata_filters: dict[str, Any] | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    top_k: int = 5

class SearchLogsTool(BaseTool):
    def __init__(self, rag_engine: RagEngine):
        self.rag_engine = rag_engine

    @property
    def name(self) -> str:
        return "search_logs"

    @property
    def description(self) -> str:
        return (
            "Search application logs using hybrid retrieval. "
            "Supports service, severity and other metadata filters."
            "Also supports temporal filters."
        )

    @property
    def args_schema(self) -> type[BaseModel]:
        return SearchLogsArgs

    def execute(self, args: BaseModel) -> ToolResult:
        if not isinstance(args, SearchLogsArgs):
            raise ToolCallingError("search_logs args cannot be anything else than SearchLogsArgs")
        
        metadata_filters: dict[str, Any] = dict(args.metadata_filters) if args.metadata_filters else {}
        if args.service:
            metadata_filters["service"] = args.service
        if args.severity:
            metadata_filters["severity"] = args.severity
            
        try:
            results = self.rag_engine.search(
                query=args.query,
                top_k=args.top_k,
                start_time=args.start_time.timestamp() if args.start_time else None,
                end_time=args.end_time.timestamp() if args.end_time else None,
                metadata_filters=metadata_filters,
                type=DocumentType.LOGS
            )
            
            return ToolResult(
                success=True,
                name=self.name,
                data=results,
                error=None
            )
        except Exception:
            logger.exception("search_logs tool execution failed")
            
            return ToolResult(
                success=False,
                name=self.name,
                data=None,
                error="An error occurred while searching application logs"
            )