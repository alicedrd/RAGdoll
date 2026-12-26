import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors
from pydantic import SecretStr

from ragdologist.core.exceptions import (
    BlacklistViolationError,
    OtherGeneratorError,
    PolicyViolatedError,
    RemoteFailureError,
    RemoteTimeoutError,
    ServiceOverloadError,
)
from ragdologist.models.api.diagnosis import DiagnosisConfidence, IncidentDiagnosis, RawLLMIncidentDiagnosis
from ragdologist.models.api.llm_context import BuiltContext
from ragdologist.services.generator_llm.gemini_generator import GeminiGenerator


def _make_context() -> BuiltContext:
    return BuiltContext(
        system_prompt="You are a technical assistant.",
        user_prompt="Extracts:\n[1 | source=app.log]\nOOM killed\n\nQuestion:\nWhat happened?",
        used_results=[],
        token_count=42,
    )


def _make_diagnosis_payload() -> dict:
    return {
        "summary": "The payment service crashed due to an out-of-memory error.",
        "affected_services": ["payment"],
        "observations": ["OOM killed in app.log"],
        "suspected_causes": ["Memory leak"],
        "evidence_indices": [1],
        "confidence": DiagnosisConfidence.HIGH.value,
        "insufficient_evidence": False,
    }


@pytest.fixture
def generator(monkeypatch: pytest.MonkeyPatch) -> GeminiGenerator:
    fake_client = MagicMock()
    monkeypatch.setattr(
        "ragdologist.services.generator_llm.gemini_generator.genai.Client",
        lambda api_key: fake_client,
    )
    monkeypatch.setattr(
        "ragdologist.services.generator_llm.gemini_generator.LocalTokenizer",
        lambda model_name: MagicMock(),
    )
    config = SimpleNamespace(
        api_key=SecretStr("fake-key"),
        model="gemini-2.5-flash",
        temperature=0.2,
    )
    return GeminiGenerator(config)  # type: ignore[arg-type]


def test_ask_returns_text_without_response_schema(generator: GeminiGenerator):
    fake_res = SimpleNamespace(text="Simple answer", candidates=[], prompt_feedback=None)
    generator._client.models.generate_content.return_value = fake_res

    result = generator.ask(_make_context())

    assert result == "Simple answer"
    call_kwargs = generator._client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-2.5-flash"
    assert call_kwargs["config"].response_mime_type is None
    assert call_kwargs["config"].response_schema is None


def test_generate_diagnosis_parses_valid_json(generator: GeminiGenerator):
    payload = _make_diagnosis_payload()
    fake_res = SimpleNamespace(
        text=json.dumps(payload),
        candidates=[],
        prompt_feedback=None,
    )
    generator._client.models.generate_content.return_value = fake_res

    diagnosis = generator.generate_diagnosis(_make_context())

    assert isinstance(diagnosis, RawLLMIncidentDiagnosis)
    assert diagnosis.summary == payload["summary"]
    assert diagnosis.confidence == DiagnosisConfidence.HIGH
    assert diagnosis.evidence_indices == [1]

    call_kwargs = generator._client.models.generate_content.call_args.kwargs
    assert call_kwargs["config"].response_mime_type == "application/json"
    assert call_kwargs["config"].response_schema is RawLLMIncidentDiagnosis


def test_generate_diagnosis_raises_on_invalid_json(generator: GeminiGenerator):
    fake_res = SimpleNamespace(
        text="not a valid json at all",
        candidates=[],
        prompt_feedback=None,
    )
    generator._client.models.generate_content.return_value = fake_res

    with pytest.raises(RemoteFailureError):
        generator.generate_diagnosis(_make_context())


def test_generate_diagnosis_raises_on_missing_schema_fields(generator: GeminiGenerator):
    fake_res = SimpleNamespace(
        text=json.dumps({"summary": "Incomplete payload"}),
        candidates=[],
        prompt_feedback=None,
    )
    generator._client.models.generate_content.return_value = fake_res

    with pytest.raises(RemoteFailureError):
        generator.generate_diagnosis(_make_context())


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (429, ServiceOverloadError),
        (401, OtherGeneratorError),
        (400, OtherGeneratorError),
        (500, RemoteFailureError),
        (503, RemoteFailureError),
        (504, RemoteTimeoutError),
    ],
)
def test_send_maps_api_errors_to_app_exceptions(
    generator: GeminiGenerator,
    status_code: int,
    expected_exc: type[Exception],
):
    api_err = errors.APIError(status_code, {"error": {"message": "boom"}})
    generator._client.models.generate_content.side_effect = api_err

    with pytest.raises(expected_exc):
        generator.generate_diagnosis(_make_context())


def test_send_raises_blacklist_error_when_prompt_blocked(generator: GeminiGenerator):
    fake_res = SimpleNamespace(
        text="",
        candidates=[],
        prompt_feedback=SimpleNamespace(block_reason="BLOCKLIST"),
    )
    generator._client.models.generate_content.return_value = fake_res

    with pytest.raises(BlacklistViolationError):
        generator.ask(_make_context())


def test_send_raises_policy_error_on_safety_finish_reason(generator: GeminiGenerator):
    fake_res = SimpleNamespace(
        text="",
        candidates=[SimpleNamespace(finish_reason="SAFETY")],
        prompt_feedback=None,
    )
    generator._client.models.generate_content.return_value = fake_res

    with pytest.raises(PolicyViolatedError):
        generator.ask(_make_context())
