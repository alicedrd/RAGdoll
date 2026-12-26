import json
from datetime import UTC, datetime, timezone

import pytest

from ragdologist.models.logs.log_event import LogEvent, LogSeverity
from ragdologist.services.parser.logs.log_event_normalize import normalize_log_event


def test_normalize_log_event_with_utc_timestamp_and_metadata():
    raw = {
        "timestamp": "2026-12-19T10:30:00Z",
        "severity": "error",
        "service": "auth-api",
        "message": "Invalid token",
        "request_id": "req-123",
        "user_id": 42,
    }

    event = normalize_log_event(raw)

    assert isinstance(event, LogEvent)
    assert event.timestamp == datetime(2026, 12, 19, 10, 30, 0, tzinfo=UTC)
    assert event.severity == LogSeverity.ERROR
    assert event.service == "auth-api"
    assert event.message == "Invalid token"
    assert event.metadata == {"request_id": "req-123", "user_id": 42}

def test_normalize_log_event_converts_offset_timestamp_to_utc():
    raw = {
        "timestamp": "2026-12-19T11:30:00+01:00",
        "severity": "WARNING",
        "service": "worker",
        "message": "Retry scheduled",
    }

    event = normalize_log_event(raw)

    assert event.timestamp == datetime(2026, 12, 19, 10, 30, 0, tzinfo=UTC)
    assert event.timestamp.tzinfo == UTC


def test_normalize_log_event_naive_timestamp_becomes_utc():
    raw = {
        "timestamp": "2026-12-19T10:30:00",
        "severity": "info",
        "service": "scheduler",
        "message": "Job started",
    }

    event = normalize_log_event(raw)

    assert event.timestamp == datetime(2026, 12, 19, 10, 30, 0, tzinfo=UTC)
    assert event.timestamp.tzinfo == UTC


@pytest.mark.parametrize("missing_field", ["timestamp", "severity", "service", "message"])
def test_normalize_log_event_missing_required_field_raises(missing_field: str):
    raw = {
        "timestamp": "2026-12-19T10:30:00Z",
        "severity": "info",
        "service": "api",
        "message": "Hello",
    }
    raw.pop(missing_field)

    with pytest.raises(ValueError):
        normalize_log_event(raw)


def test_normalize_log_event_invalid_severity_raises():
    raw = {
        "timestamp": "2026-12-19T10:30:00Z",
        "severity": "BANANE",
        "service": "api",
        "message": "Hello",
    }

    with pytest.raises(ValueError):
        normalize_log_event(raw)


def test_normalize_log_event_invalid_timestamp_raises():
    raw = {
        "timestamp": "hier matin",
        "severity": "info",
        "service": "api",
        "message": "Hello",
    }

    with pytest.raises(ValueError):
        normalize_log_event(raw)