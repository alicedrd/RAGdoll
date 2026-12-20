from datetime import datetime, timezone
import logging

from ragdoll.models.logs.log_event import LogEvent, LogSeverity
from ragdoll.services.parser.logs.log_serializer import ( 
    serialize_log_metadata,
    serialize_log_to_embedding_text,
)


def _make_event(**overrides) -> LogEvent:
    base = {
        "timestamp": datetime(2026, 12, 19, 10, 30, 0, tzinfo=timezone.utc),
        "service": "auth-api",
        "severity": LogSeverity.ERROR,
        "message": "Invalid token",
        "metadata": {},
    }
    base.update(overrides)
    return LogEvent(**base)


def test_serialize_log_to_embedding_text():
    event = _make_event()

    text = serialize_log_to_embedding_text(event)

    assert text == (
        "Service: auth-api\n"
        f"Severity: {LogSeverity.ERROR}\n"
        "Message: Invalid token"
    )


def test_serialize_log_metadata_keeps_valid_primitive_types():
    event = _make_event(
        metadata={
            "request_id": "req-123",
            "status_code": 401,
            "latency_ms": 12.5,
            "retryable": False,
        }
    )

    metadata = serialize_log_metadata(event)

    assert metadata == {
        "timestamp": event.timestamp.timestamp(),
        "timestamp_iso": "2026-12-19T10:30:00+00:00",  # à retirer si vous ne stockez pas timestamp_iso
        "service": "auth-api",
        "severity": LogSeverity.ERROR,
        "request_id": "req-123",
        "status_code": 401,
        "latency_ms": 12.5,
        "retryable": False,
    }


def test_serialize_log_metadata_rejects_unsupported_types_and_logs_warning(caplog):
    event = _make_event(
        metadata={
            "valid_key": "ok",
            "nested_dict": {"a": 1},
            "tags": ["auth", "prod"],
            "empty": None,
        }
    )

    with caplog.at_level(logging.WARNING):
        metadata = serialize_log_metadata(event)

    assert metadata["valid_key"] == "ok"
    assert "nested_dict" not in metadata
    assert "tags" not in metadata
    assert "empty" not in metadata
    assert "nested_dict" in caplog.text
    assert "tags" in caplog.text
    assert "empty" in caplog.text
