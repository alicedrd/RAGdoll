import json
import logging
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


def _compact_event_data(event: str, data: dict[str, Any]) -> dict[str, Any]:
    """Keep buffered trace events concise and JSON-serializable."""
    compact: dict[str, Any] = {"event": event}
    for key, value in data.items():
        if event == "agent_completed" and key == "diagnosis":
            # Full diagnosis is stored directly on DiagnosisPipelineOutput / eval reports.
            continue
        if event == "tool_completed" and key == "result" and isinstance(value, BaseModel):
            res = value.model_dump(mode="json")
            res_data = res.get("data")
            summary: dict[str, Any] = {
                "name": res.get("name"),
                "success": res.get("success"),
                "error": res.get("error"),
            }
            if isinstance(res_data, list):
                summary["count"] = len(res_data)
                record_ids = [
                    item.get("record_id")
                    for item in res_data
                    if isinstance(item, dict) and item.get("record_id") is not None
                ]
                if record_ids:
                    summary["record_ids"] = record_ids
            elif isinstance(res_data, dict):
                summary["keys"] = sorted(res_data.keys())
            compact[key] = summary
            continue
        if isinstance(value, BaseModel):
            compact[key] = value.model_dump(mode="json")
        else:
            compact[key] = value
    return compact


class AgentTracer:
    """
    Keeps track of agent events via structured logging and an in-memory buffer.
    """

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def record(self, event: str, **data) -> None:
        self.events.append(_compact_event_data(event, data))
        if data:
            payload = json.dumps(data, default=str, ensure_ascii=False)
            logger.info("agent_event | event=%s | %s", event, payload)
        else:
            logger.info("agent_event | event=%s", event)
