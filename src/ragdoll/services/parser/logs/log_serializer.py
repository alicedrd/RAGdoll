import logging

from ragdoll.models.logs.log_event import LogEvent
from ragdoll.types import JsonValue


logger = logging.getLogger(__name__)

def serialize_log_to_embedding_text(event: LogEvent) -> str:
    """
    Produit le texte que le vector store utilisera pour la recherche sémantique.
    """
    
    return (
        f"Service: {event.service}\n"
        f"Severity: {event.severity}\n"
        f"Message: {event.message}"
    )

def serialize_log_metadata(event: LogEvent) -> dict[str, JsonValue]:
    """
    Produit les métadonnées de stockage dans le vector store.
    """
    
    metadata: dict[str, JsonValue] = {
        "timestamp": event.timestamp.isoformat(),
        "service": event.service,
        "severity": event.severity.value
    }
    
    # on ajoute les métadonnées originales de l'event ("metadata": ...)
    for key, value in event.metadata.items():
        if isinstance(value, (str, int, float, bool)):
            metadata[key] = value
        else:
            logger.warning(f"metadata {key} rejected : type {type(value)} not accepted.")
            
    return metadata
    