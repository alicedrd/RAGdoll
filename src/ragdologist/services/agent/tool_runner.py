import logging
from typing import Any

from pydantic import ValidationError

from ragdologist.core.exceptions import ToolCallingError
from ragdologist.models.agent.tools import ToolCall, ToolResult
from ragdologist.services.agent.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)


class ToolRunner:
    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def execute(self, tc: ToolCall) -> ToolResult:
        try:
            tool = self.registry.get(tc.name)
            args = tool.args_schema.model_validate(tc.args)
            result = tool.execute(args)

        # this error means LLM did not respect args schema
        except ValidationError as exc:
            result = ToolResult(
                success=False,
                name=tc.name,
                error=f"Invalid tool arguments: {exc}",
            )

        except ToolCallingError as e:
            result = ToolResult(
                success=False,
                name=tc.name,
                error=str(e)
            )

        # other exceptions are not intercepted,
        # since we want fatal exceptions to stop the agentic loop
        
        result.call_id = tc.id
        return result