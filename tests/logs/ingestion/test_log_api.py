from unittest.mock import MagicMock
from fastapi.testclient import TestClient
import pytest

from ragdologist.api.deps import get_rag_engine_dep
from ragdologist.core.exceptions import EmptyFileParsingError, WrongEncodingError
from ragdologist.main import app
from ragdologist.models.api.logs import AddLogsResponse  
from ragdologist.models.logs.log_parsing import EventParsingError


@pytest.fixture
def mock_service() -> MagicMock:
    return MagicMock()


@pytest.fixture
def client(mock_service: MagicMock):
    app.dependency_overrides[get_rag_engine_dep] = lambda: mock_service
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_post_logs_success(client: TestClient, mock_service: MagicMock):
    mock_service.ingest_logs.return_value = AddLogsResponse(
        doc_id="doc-123",
        accepted=2,
        rejected=1,
        errors=[
            EventParsingError(
                event_index=1,
                error_message="invalid format : a log event must be a dictionary",
                event_preview="42",
            )
        ],
    )

    payload = b'[{"message": "ok"}]'
    response = client.post(
        "/api/v1/logs", 
        files={"file": ("app.json", payload, "application/json")},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["doc_id"] == "doc-123"
    assert data["accepted"] == 2
    assert data["rejected"] == 1
    assert len(data["errors"]) == 1
    assert data["errors"][0]["event_index"] == 1

    mock_service.ingest_logs.assert_called_once_with(payload, filename="app.json")


def test_post_logs_all_rejected_returns_none_doc_id(
    client: TestClient, mock_service: MagicMock
):
    mock_service.ingest_logs.return_value = AddLogsResponse(
        doc_id=None,
        accepted=0,
        rejected=2,
        errors=[
            EventParsingError(
                event_index=0,
                error_message="missing required field",
                event_preview="{}",
            ),
            EventParsingError(
                event_index=1,
                error_message="invalid severity",
                event_preview='{"severity": "BANANE"}',
            ),
        ],
    )

    response = client.post(
        "/api/v1/logs",
        files={"file": ("broken.json", b"[{}]", "application/json")},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["doc_id"] is None
    assert data["accepted"] == 0
    assert data["rejected"] == 2
    assert len(data["errors"]) == 2


def test_post_logs_wrong_encoding_returns_error(
    client: TestClient, mock_service: MagicMock
):
    mock_service.ingest_logs.side_effect = WrongEncodingError(filename="bad.json")

    response = client.post(
        "/api/v1/logs",
        files={"file": ("bad.json", b"\xff\xfe", "application/json")},
    )

    assert response.status_code == 422


def test_post_logs_empty_file_returns_error(
    client: TestClient, mock_service: MagicMock
):
    mock_service.ingest_logs.side_effect = EmptyFileParsingError(filename="empty.jsonl")

    response = client.post(
        "/api/v1/logs",
        files={"file": ("empty.jsonl", b"   ", "application/json")},
    )

    assert response.status_code == 400


def test_post_logs_missing_file_returns_422(
    client: TestClient, mock_service: MagicMock
):
    response = client.post("/api/v1/logs")

    assert response.status_code == 422
    mock_service.ingest_logs.assert_not_called()
