from enum import StrEnum
import json
from typing import Any

from pydantic import BaseModel, Field

from ragdoll.models.agent.tools import ToolCall, ToolResult
from ragdoll.models.api.search import SearchResElement


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"

class AgentMessage(BaseModel):
    role: MessageRole
    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_result: ToolResult | None = None

class AgentState(BaseModel):
    message_history: list[AgentMessage] = Field(default_factory=list) 
    iteration: int = 0
    max_iterations: int = 5
    # to prevent the agent from doing the exact same tool call (name + args)
    # twice
    seen_calls: set[str] = Field(default_factory=set)
    evidence_logs: list[SearchResElement] = Field(default_factory=list) 
    evidence_docs: list[SearchResElement] = Field(default_factory=list)
    
    @staticmethod
    def make_call_key(call: ToolCall) -> str:
        """
        Returns a deterministic key representing a tool call.
        Used to prevent the agent from calling the same tool
        with the same args twice.
        """
        
        normalized_args = json.dumps(call.args, sort_keys=True, default=str)
        return f"{call.name}:{normalized_args}"
    