import json
import logging

logger = logging.getLogger(__name__)

class AgentTracer:
    """
    Keeps track of agent events.
    Minimal implementation for now.
    """
    
    def record(self, event: str, **data) -> None:
        if data:
            payload = json.dumps(data, default=str, ensure_ascii=False)
            logger.info("agent_event | event=%s | %s", event, payload)
        else:
            logger.info("agent_event | event=%s", event)