from dataclasses import field, dataclass
import json
import logging
from typing import Any, cast

from ragdoll.core.exceptions import UnprocessableLogsError
from ragdoll.models.logs.log_event import LogEvent
from ragdoll.services.parser.log_event_normalize import normalize_log_event

logger = logging.getLogger(__name__)

@dataclass
class EventIngestionError:
    event_index: int
    error_message: str
    event_preview: str
    
    
@dataclass(slots=True)
class FileIngestionResult:
    """
    Objet contenant le résultat intégral de l'ingestion d'un fichier.
    Il est destiné à la circulation interne (sera envoyé au sous-module RAG engine).
    """
    
    accepted_events: list[LogEvent] = field(default_factory=list)
    errors: list[EventIngestionError] = field(default_factory=list)
    
    @property
    def nb_accepted(self) -> int:
        return len(self.accepted_events)
    
    @property
    def nb_rejected(self) -> int:
        return len(self.errors)
    
    
def _str_preview(raw_obj: object, max_length: int = 160) -> str:
    """Renvoie une preview lisible d'un event."""
    
    text = str(raw_obj)
    if len(text) > max_length:
        return text[: max_length - 3] + "..."
    return text

def _parse_log_event(event_index: int, raw_log_event: object, results: FileIngestionResult) -> None:
    """
    Si l'event est accepté, l'ajoute dans results,
    sinon ajoute dans results l'erreur qui a causé le rejet.
    """
    
    if not isinstance(raw_log_event, dict):
        return results.errors.append(EventIngestionError(
            event_index=event_index, 
            event_preview=_str_preview(raw_log_event),
            error_message="invalid format : a log event must be a dictionary"
        ))
    
    # JSON GARANTIT qu'un dict a forcément des keys en str
    raw_log_event = cast(dict[str, Any], raw_log_event)
    try:
        return results.accepted_events.append(normalize_log_event(raw_log_event))
    except ValueError as e:
        logger.warning(f"event {event_index} rejected : {e!s}")
        return results.errors.append(EventIngestionError(
            event_index=event_index, 
            event_preview=_str_preview(raw_log_event),
            error_message=f"event rejected : {e!s}"
        ))
        

def parse_log_file(log_file_content: str) -> FileIngestionResult:
    """
    Produit un objet FileIngestionResult à partir d'un fichier brut de logs.
    Prend en charge le JSON classique ([e1, e2, e3...]) et le JSONL (un event dict par ligne).
    """
    
    
    results = FileIngestionResult()
    log_file_content = log_file_content.strip()
    
    # le fichier est vide, donc on renvoie un résultat vide
    if not log_file_content:
        return results

    # à partir d'ici il y a 2 cas:
    # soit c'est du JSON classique : [event1, event2] ..
    # soit du JSONL, json per line, où chaque ligne est un dictionnaire (un event)
    # si le fichier ne commence pas par "[", ce n'est pas du JSON classique
    
    if log_file_content.startswith('['):
        # mode JSON classique
        try:
            json_payload = json.loads(log_file_content)
        except json.JSONDecodeError as e:
            raise UnprocessableLogsError(f"invalid JSON array: {e.msg}") 
        
        if not isinstance(json_payload, list):
            raise UnprocessableLogsError(f"expected a JSON array (a list) and got {type(json_payload).__name__}")

        for event_index, raw_log_event in enumerate(json_payload):
            _parse_log_event(event_index, raw_log_event, results=results)
        return results
    
    # mode JSONL
    for line_index, line in enumerate(log_file_content.splitlines(), start=1):
        line = line.strip()
        # on skip les lignes vides
        if not line:
            continue

        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            results.errors.append(EventIngestionError(
                    event_index=line_index,
                    error_message=f"malformed JSONL line: {exc.msg}",
                    event_preview=_str_preview(line),
            ))
            continue
        _parse_log_event(line_index, item, results=results)
        
    return results