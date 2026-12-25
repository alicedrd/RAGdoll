from ragdoll.core.exceptions import ToolCallingError
from ragdoll.models.agent.tools import ToolDefinition
from ragdoll.services.agent.tool_catalog.base_tool import BaseTool


class ToolRegistry:

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool '{tool.name}' is already registered")

        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolCallingError(f"tool '{name}' is unknown")

    def get_all(self) -> list[BaseTool]:
        return list(self._tools.values())
    
    def get_definitions(self) -> list[ToolDefinition]:
        return [t.to_definition() for t in self._tools.values()]