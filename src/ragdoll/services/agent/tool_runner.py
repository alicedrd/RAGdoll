import logging
from typing import Any

from pydantic import ValidationError

from ragdoll.core.exceptions import ToolCallingError
from ragdoll.models.agent.tools import ToolResult
from ragdoll.services.agent.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)


class ToolRunner:
    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def execute(
        self,
        name: str,
        # args requested by the LLM :
        # we have yet to check if they respect expected schema
        raw_args: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            tool = self.registry.get(name)
            args = tool.args_schema.model_validate(raw_args)
            result = tool.execute(args)

        # this error means LLM did not respect args schema
        except ValidationError as exc:
            result = ToolResult(
                success=False,
                name=name,
                error=f"Invalid tool arguments: {exc}",
            )

        except ToolCallingError as e:
            result = ToolResult(
                success=False,
                name=name,
                error=str(e)
            )

        # other exceptions are not intercepted,
        # since we want fatal exceptions to stop the agentic loop
        
        return result.model_dump(mode="json")