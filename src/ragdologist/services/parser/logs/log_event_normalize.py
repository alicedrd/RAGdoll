from datetime import datetime, timezone, UTC
from typing import Any

from ragdologist.models.logs.log_event import LogEvent, LogSeverity

### le but de la normalisation des logs est de pouvoir accepter
# des formats de logs dont les champs ont des noms variables
# (et des valeurs en formats variables)

# tables d'alias :
# champs génériques
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "timestamp": ("timestamp", "@timestamp", "time", "ts"),
    "severity": ("severity", "level", "lvl"),
    "service": ("service", "service_name", "app", "logger"),
    "message": ("message", "msg", "text"),
}

# niveaux de log
SEVERITY_ALIASES: dict[str, LogSeverity] = {
    "debug": LogSeverity.DEBUG,
    "dbg": LogSeverity.DEBUG,
    "info": LogSeverity.INFO,
    "information": LogSeverity.INFO,
    "warn": LogSeverity.WARNING,
    "warning": LogSeverity.WARNING,
    "err": LogSeverity.ERROR,
    "error": LogSeverity.ERROR,
    "crit": LogSeverity.CRITICAL,
    "critical": LogSeverity.CRITICAL,
    "fatal": LogSeverity.CRITICAL,
}

def normalize_timestamp(raw_timestamp: object) -> datetime:
    """
    Normalise un time stamp (convertit depuis une str le cas échéant),
    et fixe le fuseau à UTC s'il était manquant.
    """
    
    if isinstance(raw_timestamp, datetime):
        normalized_timestamp = raw_timestamp
    elif isinstance(raw_timestamp, str):
        normalized_timestamp = datetime.fromisoformat(raw_timestamp)
    else:
        raise TypeError(f"invalid timestamp: {raw_timestamp!r}")

    # on fixe le fuseau du timestamp à UTC s'il n'était pas renseigné
    if normalized_timestamp.tzinfo is None:
        return normalized_timestamp.replace(tzinfo=UTC)
    return normalized_timestamp.astimezone(UTC)

def _normalize_severity(raw_severity: object) -> LogSeverity:
    """Normalise le niveau/la sévérité d'un log."""
    
    if not isinstance(raw_severity, str):
        raise TypeError(f"invalid severity type: {type(raw_severity).__name__}")
    normalized_severity = SEVERITY_ALIASES.get(raw_severity.strip().lower())
    if normalized_severity is None:
        raise ValueError(f"unknown severity value: {raw_severity!r}")
    return normalized_severity

def _extract_raw_field(remaining_dict: dict[str, Any], canonical_name: str) -> Any:
    """
    Cherche dans le dictionnaire passé un champ dont le nom
    correspond à un des alias de canonical_name et renvoie sa valeur,
    tout en altérant remaining_dict pour supprimer le champ traité.
    """
    
    for alias in FIELD_ALIASES[canonical_name]:
        if alias in remaining_dict:
            return remaining_dict.pop(alias)
    return None

def normalize_log_event(raw_log_dict: dict[str, Any]) -> LogEvent:
    """
    Normalise un dictionnaire représenté un évènement log
    en le transformant en notre modèle LogEvent.
    """
    
    remaining_fields = dict(raw_log_dict) 
    raw_timestamp = _extract_raw_field(remaining_fields, "timestamp")
    raw_severity = _extract_raw_field(remaining_fields, "severity")
    service = _extract_raw_field(remaining_fields, "service")
    message = _extract_raw_field(remaining_fields, "message")

    # s'il manque un des champs obligatoires, on rejette
    missing = [
        name for name, value in (
            ("timestamp", raw_timestamp),
            ("severity", raw_severity),
            ("service", service),
            ("message", message),
        ) if value is None
    ]
    if missing:
        raise ValueError(f"missing required log fields: {', '.join(missing)}")

    # on renvoie le LogEvent normalisé
    return LogEvent(
        timestamp=normalize_timestamp(raw_timestamp),
        severity=_normalize_severity(raw_severity),
        service=str(service),
        message=str(message),
        metadata=remaining_fields
    )