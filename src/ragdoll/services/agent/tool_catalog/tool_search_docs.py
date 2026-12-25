import logging
from typing import Any, override

from pydantic import BaseModel

from ragdoll.core.exceptions import ToolCallingError
from ragdoll.models.agent.tools import ToolResult
from ragdoll.services.agent.tool_catalog.base_tool import BaseTool
from ragdoll.services.rag import RagEngine
from ragdoll.types import DocumentType

logger = logging.getLogger(__name__)

class SearchDocsArgs(BaseModel):
    query: str
    metadata_filters: dict[str, Any] | None = None
    top_k: int = 5

class SearchDocsTool(BaseTool):
    def __init__(self, rag_engine: RagEngine):
        self.rag_engine = rag_engine

    @property
    def name(self) -> str:
        return "search_docs"

    @property
    def description(self) -> str:
        return (
            "Search application docs using hybrid retrieval. "
            "Supports service, severity and other metadata filters."
            "Also supports temporal filters."
        )

    @property
    def args_schema(self) -> type[BaseModel]:
        return SearchDocsArgs

    def execute(self, args: BaseModel) -> ToolResult:
        if not isinstance(args, SearchDocsArgs):
            raise ToolCallingError("search_docs args cannot be anything else than SearchDocsArgs")
        
        try:
            results = self.rag_engine.search(
                query=args.query,
                top_k=args.top_k,
                metadata_filters=args.metadata_filters,
                type=DocumentType.DOCS
            )
            
            return ToolResult(
                success=True,
                name=self.name,
                data=results,
                error=None
            )
        except Exception:
            logger.exception("search_docs tool execution failed")
            
            return ToolResult(
                success=False,
                name=self.name,
                data=None,
                error="An error occurred while searching application docs"
            )