import logging

from ragdologist.models.logs.log_event import LogEvent
from ragdologist.types import JsonValue, JSON_VALUE_TYPES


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
    
    metadata: dict[str, JsonValue] = {}

    if event.timestamp is not None:
        # timestamp float UNIX : sert au filtrage temporel
        metadata["timestamp"] = event.timestamp.timestamp()
        # timestamp str ISO : sert au pretty print
        metadata["timestamp_iso"] = event.timestamp.isoformat()

    if event.service is not None:
        metadata["service"] = event.service

    if event.severity is not None:
        metadata["severity"] = event.severity.value
    
    # on ajoute les métadonnées originales de l'event ("metadata": ...)
    for key, value in event.metadata.items():
        if isinstance(value, JSON_VALUE_TYPES):
            metadata[key] = value
        else:
            logger.warning(f"metadata {key} rejected : type {type(value)} not accepted.")
            
    return metadata
    