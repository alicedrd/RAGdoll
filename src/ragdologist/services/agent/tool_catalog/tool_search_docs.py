import logging
from typing import Any, override

from pydantic import BaseModel

from ragdologist.core.exceptions import ToolCallingError
from ragdologist.models.agent.tools import ToolResult
from ragdologist.services.agent.tool_catalog.base_tool import BaseTool
from ragdologist.services.retriever.base_retriever import BaseRetriever
from ragdologist.types import DocumentType

logger = logging.getLogger(__name__)

class SearchDocsArgs(BaseModel):
    query: str
    metadata_filters: dict[str, Any] | None = None
    top_k: int = 5

class SearchDocsTool(BaseTool):
    def __init__(self, retr: BaseRetriever):
        self._retriever = retr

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
            results = self._retriever.search(
                query=args.query,
                nb_results=args.top_k,
                metadata_filters=args.metadata_filters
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