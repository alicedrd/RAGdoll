import json
from unittest.mock import MagicMock
import pytest

from ragdoll.core.exceptions import EmptyFileParsingError, WrongEncodingError
from ragdoll.services.rag import RagEngine 


def _make_service_for_ingestion() -> tuple[RagEngine, MagicMock]:
    mock_retriever = MagicMock()
    mock_retriever.add_records.return_value = "doc-123"
    mock_generator = MagicMock()

    service = RagEngine(retriever=mock_retriever, generator=mock_generator)
    return service, mock_retriever


def test_ingest_logs_invalid_utf8_raises_wrong_encoding():
    service, mock_retriever = _make_service_for_ingestion()
    bad_bytes = b"\xff\xfe\x00\x01"

    with pytest.raises(WrongEncodingError) as exc_info:
        service.ingest_logs(bad_bytes, filename="bad.json")

    assert exc_info.value.filename == "bad.json"
    mock_retriever.add_records.assert_not_called()


def test_ingest_logs_empty_file_raises_empty_file_error():
    service, mock_retriever = _make_service_for_ingestion()

    with pytest.raises(EmptyFileParsingError) as exc_info:
        service.ingest_logs(b"   \n\t  ", filename="empty.jsonl")

    assert exc_info.value.filename == "empty.jsonl"
    mock_retriever.add_records.assert_not_called()


def test_ingest_logs_all_rejected_does_not_call_retriever():
    service, mock_retriever = _make_service_for_ingestion()
    payload = json.dumps([123, {"message": "missing fields"}]).encode("utf-8")

    response = service.ingest_logs(payload, filename="broken.json")

    assert response.accepted == 0
    assert response.rejected == 2
    assert len(response.errors) == 2
    assert response.doc_id is None
    mock_retriever.add_records.assert_not_called()


def test_ingest_logs_mixed_valid_and_invalid_persists_valid_only():
    service, mock_retriever = _make_service_for_ingestion()
    payload = json.dumps([
        {
            "timestamp": "2026-12-19T10:00:00Z",
            "severity": "info",
            "service": "api",
            "message": "User logged in",
            "user_id": 42,
        },
        "not a dict",
    ]).encode("utf-8")

    response = service.ingest_logs(payload, filename="mixed.json")

    assert response.doc_id == "doc-123"
    assert response.accepted == 1
    assert response.rejected == 1
    assert len(response.errors) == 1

    mock_retriever.add_records.assert_called_once()
    texts, metadatas = mock_retriever.add_records.call_args.args
    assert len(texts) == 1
    assert "User logged in" in texts[0]
    assert len(metadatas) == 1
    assert metadatas[0]["service"] == "api"
    assert metadatas[0]["user_id"] == 42
