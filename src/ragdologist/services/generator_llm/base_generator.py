from abc import ABC, abstractmethod
from dataclasses import dataclass

from pydantic import BaseModel

from ragdologist.models.agent.agent_state import AgentMessage
from ragdologist.models.agent.response import AgentResponse
from ragdologist.models.agent.tools import ToolDefinition
from ragdologist.models.api.diagnosis import RawLLMIncidentDiagnosis
from ragdologist.models.api.llm_context import BuiltContext
from ragdologist.models.llm_config.llm_config import LLMConfig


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
    def generate_structured[TModel: BaseModel](
        self,
        context: BuiltContext,
        response_schema: type[TModel],
        *,
        temperature: float | None = None,
    ) -> TModel:
        pass

    @abstractmethod
    def generate_diagnosis(self, context: BuiltContext) -> RawLLMIncidentDiagnosis:
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        pass