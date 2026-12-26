import json
from datetime import datetime, timezone

import pytest

from ragdologist.models.logs.log_event import LogEvent, LogSeverity
from ragdologist.services.parser.logs.log_parser import parse_log_file


def test_parse_json_logs_empty_inputs():
    for content in ["", "   \n\t  ", "[]"]:
        result = parse_log_file(content)
        assert result.nb_accepted == 0
        assert result.nb_rejected == 0
        assert result.accepted_events == []
        assert result.errors == []


def test_parse_json_logs_array_with_mixed_valid_and_invalid():
    payload = json.dumps([
        {
            "timestamp": "2026-12-19T10:00:00Z",
            "severity": "info",
            "service": "api",
            "message": "First valid log",
        },
        "not a dict",
        {
            "timestamp": "2026-12-19T10:01:00Z",
            "severity": "UNKNOWN",
            "service": "api",
            "message": "Bad severity",
        },
        {
            "timestamp": "2026-12-19T10:02:00Z",
            "severity": "error",
            "service": "db",
            "message": "Second valid log",
        },
    ])

    result = parse_log_file(payload)

    assert result.nb_accepted == 2
    assert result.nb_rejected == 2
    assert [e.message for e in result.accepted_events] == ["First valid log", "Second valid log"]
    assert [err.event_index for err in result.errors] == [1, 2]


def test_parse_json_logs_jsonl_skips_corrupted_line():
    content = "\n".join([
        json.dumps({
            "timestamp": "2026-12-19T10:00:00Z",
            "severity": "info",
            "service": "api",
            "message": "Line 1 OK",
        }),
        "{ligne json cassée",
        "",
        json.dumps({
            "timestamp": "2026-12-19T10:01:00Z",
            "severity": "warning",
            "service": "api",
            "message": "Line 4 OK",
        }),
        "42",
    ])

    result = parse_log_file(content)

    assert result.nb_accepted == 2
    assert result.nb_rejected == 2
    assert [e.message for e in result.accepted_events] == ["Line 1 OK", "Line 4 OK"]
    assert [err.event_index for err in result.errors] == [2, 5]


def test_parse_json_logs_all_invalid_array_elements():
    payload = json.dumps([123, {"message": "missing fields"}])

    result = parse_log_file(payload)

    assert result.nb_accepted == 0
    assert result.nb_rejected == 2
