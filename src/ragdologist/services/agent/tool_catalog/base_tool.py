from abc import ABC, abstractmethod

from pydantic import BaseModel

from ragdologist.models.agent.tools import ToolDefinition, ToolResult


class BaseTool(ABC):
    """
    Abstract class representing a tool the agent can call.
    It can also retrieve information about it (especially the arguments schema).
    Tools are exposed to the agent through the ToolRunner.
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
    
    def to_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            args_schema=self.args_schema.model_json_schema()
        )

    @abstractmethod
    def execute(self, args: BaseModel) -> ToolResult:
        pass
