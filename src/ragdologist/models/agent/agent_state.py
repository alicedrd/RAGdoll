from enum import StrEnum
import json
import logging
from typing import Any

from pydantic import BaseModel, Field

from ragdologist.core.exceptions import InvalidToolResultError
from ragdologist.models.agent.tools import ToolCall, ToolResult
from ragdologist.models.api.search import SearchResElement
from ragdologist.types import DocumentType


logger = logging.getLogger(__name__)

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
    # to prevent the agent from doing the exact same tool call (name + args)
    # twice
    seen_calls: set[str] = Field(default_factory=set)
    # to deduplicate evidence entries,
    # we want to make sure there's strictly no record_id overlap even
    # between the two kinds of evidences
    seen_evidences: set[str] = Field(default_factory=set)
    evidence_logs: list[SearchResElement] = Field(default_factory=list) 
    evidence_docs: list[SearchResElement] = Field(default_factory=list)
    
    def record_evidence(self, tool_res: ToolResult) -> None:
        if tool_res.data is None:
            return
        
        if not isinstance(tool_res.data, list):
            raise InvalidToolResultError("data attribute of a ToolResult must be a list")
        
        for elm in tool_res.data:
            if not isinstance(elm, SearchResElement):
                raise InvalidToolResultError("elements within ToolResult.data must be instances of SearchResElement")
            
            if elm.record_id in self.seen_evidences:
                logger.warning(f"record id {elm.record_id} already recorded in this AgentState's evidences. skipping")
                continue
            
            self.seen_evidences.add(elm.record_id)
            if elm.doc_type == DocumentType.LOGS:
                self.evidence_logs.append(elm)
            elif elm.doc_type == DocumentType.DOCS:
                self.evidence_docs.append(elm)
            else:
                raise InvalidToolResultError(f"invalid doc_type of a ToolResult.data element : {elm.doc_type}")