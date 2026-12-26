from typing import Any
import json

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
    
    def make_call_key(self) -> str:
        """
        Returns a deterministic key representing this tool call.
        Used to prevent the agent from calling the same tool
        with the same args twice.
        """
        
        normalized_args = json.dumps(self.args, sort_keys=True, default=str)
        return f"{self.name}:{normalized_args}"
    
    

class ToolResult(BaseModel):
    call_id: str | None = None
    name: str
    success: bool
    # data directly returned by tools (BaseTool inheritants)
    # are Pydantic models : the serialization only occurs
    # when ToolExecutor retrieves the ToolResult and .model_dump() data if available
    data: Any | None = None
    error: str | None = None
    