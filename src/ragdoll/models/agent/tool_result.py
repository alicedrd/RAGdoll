from typing import Any

from pydantic import BaseModel


class ToolResult(BaseModel):
    success: bool
    # data directly returned by tools (BaseTool inheritants)
    # are Pydantic models : the serialization only occurs
    # when ToolExecutor retrieves the ToolResult and .model_dump() data if available
    data: Any | None = None
    error: str | None = None