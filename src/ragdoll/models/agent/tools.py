from typing import Any

from pydantic import BaseModel


class ToolDefinition(BaseModel):
    name: str
    description: str
    args_schema: dict[str, Any]
    

class ToolCall(BaseModel):
    # some providers require an id to be linked
    # to a tool call, in order to identify 
    # which call the answer is related t
    id: str | None = None
    name: str
    args: dict[str, Any]
    

class ToolResult(BaseModel):
    call_id: str | None = None
    name: str
    success: bool
    # data directly returned by tools (BaseTool inheritants)
    # are Pydantic models : the serialization only occurs
    # when ToolExecutor retrieves the ToolResult and .model_dump() data if available
    data: Any | None = None
    error: str | None = None
    
