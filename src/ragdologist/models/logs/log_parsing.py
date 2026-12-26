from openai import BaseModel
from pydantic import Field

from ragdologist.models.logs.log_event import LogEvent


class EventParsingError(BaseModel):
    event_index: int
    error_message: str
    event_preview: str
    
    
class LogFileParsingResult(BaseModel):
    """
    Objet contenant le résultat intégral de l'ingestion d'un fichier.
    Il est destiné à la circulation interne (sera envoyé au sous-module RAG engine).
    """
    
    accepted_events: list[LogEvent] = Field(default_factory=list)
    errors: list[EventParsingError] = Field(default_factory=list)
    
    @property
    def nb_accepted(self) -> int:
        return len(self.accepted_events)
    
    @property
    def nb_rejected(self) -> int:
        return len(self.errors)