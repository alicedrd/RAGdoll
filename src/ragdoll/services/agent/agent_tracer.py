import logging

logger = logging.getLogger(__name__)

class AgentTracer:
    """
    Keeps track of agent events.
    Minimal implementation for now.
    """
    
    def record(self, event: str, **data) -> None:
        logger.info(
            "agent_event",
            extra={
                "event": event,
                **data,
            },
        )