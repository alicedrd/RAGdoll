from abc import ABC, abstractmethod
from dataclasses import dataclass

from ragdoll.models.agent.agent_state import AgentMessage
from ragdoll.models.agent.response import AgentResponse
from ragdoll.models.agent.tools import ToolDefinition
from ragdoll.models.api.diagnosis import RawLLMIncidentDiagnosis
from ragdoll.models.api.llm_context import BuiltContext
from ragdoll.models.llm_config.llm_config import LLMConfig


class BaseGenerator(ABC):
    
    @abstractmethod
    def __init__(self, config: LLMConfig):
        pass
    
    @abstractmethod
    def count_tokens(
        self, 
        text: str,
        fallback_chars_per_token: float
    ) -> int:
        pass

    @abstractmethod
    def ask(self, context: BuiltContext) -> str:
        pass
    
    @abstractmethod
    def ask_agent(
        self,
        system_prompt: str,
        message_history: list[AgentMessage],
        tool_definitions: list[ToolDefinition]
    ) -> AgentResponse:
        pass
    
    @abstractmethod
    def generate_diagnosis(self, context: BuiltContext) -> RawLLMIncidentDiagnosis:
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        pass