from abc import ABC, abstractmethod
from dataclasses import dataclass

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
    def ask(self, question: str, context: list[str]) -> str:
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        pass