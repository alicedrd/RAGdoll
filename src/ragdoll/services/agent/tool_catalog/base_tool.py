from abc import ABC, abstractmethod

from pydantic import BaseModel

from ragdoll.models.agent.tool_result import ToolResult


class BaseTool(ABC):
    """
    Abstract class representing a tool the agent can call.
    It can also retrieve information about it (especially the arguments schema).
    Tools are exposed to the agent through the ToolRegistry.
    """
    

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        pass

    @property
    @abstractmethod
    def args_schema(self) -> type[BaseModel]:
        pass

    @abstractmethod
    def execute(self, args: BaseModel) -> ToolResult:
        pass