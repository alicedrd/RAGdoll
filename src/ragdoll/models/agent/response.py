
from pydantic import BaseModel, Field

from ragdoll.models.agent.tools import ToolCall


class AgentResponse(BaseModel):
    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)