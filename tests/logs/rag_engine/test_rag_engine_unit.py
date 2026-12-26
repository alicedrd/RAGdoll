from unittest.mock import MagicMock

import pytest

from ragdologist.core.exceptions import RagEngineInternalError
from ragdologist.models.api.diagnosis import (
    DiagnosisConfidence,
    IncidentDiagnosis,
    RawLLMIncidentDiagnosis,
)
from ragdologist.models.api.llm_context import BuiltContext
from ragdologist.models.api.search import SearchResElement
from ragdologist.models.registry.query_record import QueryRecord, QueryType
from ragdologist.services.rag import RagEngine
from ragdologist.types import DocumentType


class FakeRetriever:
    def __init__(self, results: list[SearchResElement]):
        self._results = results
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, nb_results: int) -> list[SearchResElement]:
        self.calls.append((query, nb_results))
        return self._results


class FakeGenerator:
    def __init__(
        self,
        raw_diagnosis: RawLLMIncidentDiagnosis | None = None,
        answer: str = "Réponse simple",
        model_name: str = "fake-gemini",
    ):
        self._raw_diagnosis = raw_diagnosis
        self._answer = answer
        self._model_name = model_name
        self.last_context: BuiltContext | None = None

    def get_model_name(self) -> str:
        return self._model_name

    def count_tokens(self, text: str, fallback_chars_per_token: float) -> int:
        return max(1, len(text.split()))

    def ask(self, context: BuiltContext) -> str:
        self.last_context = context
        return self._answer

    def generate_diagnosis(self, context: BuiltContext) -> RawLLMIncidentDiagnosis:
        self.last_context = context
        assert self._raw_diagnosis is not None
        return self._raw_diagnosis


def _make_search_results() -> list[SearchResElement]:
    return [
        SearchResElement(
            doc_id="doc1",
            record_id="doc1_0",
            extract="OOM killed payment-service",
        ),
        SearchResElement(
            doc_id="doc1",
            record_id="doc1_1",
            extract="Restarting container payment-service"
        ),
    ]


def _make_raw_diagnosis(
    evidence_indices: list[int] | None = None,
    confidence: DiagnosisConfidence = DiagnosisConfidence.HIGH,
    insufficient_evidence: bool = False,
) -> RawLLMIncidentDiagnosis:
    return RawLLMIncidentDiagnosis(
        summary="Le service de paiement a été arrêté faute de mémoire.",
        affected_services=["payment-service"],
        observations=["OOM killed dans les logs"],
        suspected_causes=["Fuite mémoire"],
        evidence_indices=[1, 2] if evidence_indices is None else evidence_indices,
        confidence=confidence,
        insufficient_evidence=insufficient_evidence,
    )


def _make_engine(
    results: list[SearchResElement],
    raw_diagnosis: RawLLMIncidentDiagnosis | None = None,
    answer: str = "Réponse simple",
) -> tuple[RagEngine, FakeRetriever, FakeGenerator]:
    log_retr = FakeRetriever(results)
    docs_retr = FakeRetriever(results)
    gen = FakeGenerator(raw_diagnosis=raw_diagnosis, answer=answer)
    engine = RagEngine(
        log_retriever=log_retr, 
        docs_retriever=docs_retr,
        generator=gen,
        context_token_limit=2000,
    )
    return engine, log_retr, gen


def test_generate_diagnosis_resolves_and_deduplicates_indices():
    results = _make_search_results()
    raw = _make_raw_diagnosis(evidence_indices=[2, 1, 2])
    engine, log_retr, _ = _make_engine(results, raw_diagnosis=raw)

    diagnosis = engine.generate_diagnosis("Que s'est-il passé ?", top_k=5, session=None)

    assert isinstance(diagnosis, IncidentDiagnosis)
    assert diagnosis.diagnosis.evidence_ids == ["doc1_1", "doc1_0"]
    assert diagnosis.diagnosis.confidence == DiagnosisConfidence.HIGH
    assert log_retr.calls == [("Que s'est-il passé ?", 5)]


@pytest.mark.parametrize("bad_indices", [[0], [3], [-1], [1, 99]])
def test_generate_diagnosis_raises_on_out_of_range_evidence_index(
    bad_indices: list[int],
):
    results = _make_search_results()
    raw = _make_raw_diagnosis(evidence_indices=bad_indices)
    engine, _, _ = _make_engine(results, raw_diagnosis=raw)
    session = MagicMock()

    with pytest.raises(RagEngineInternalError, match="out of range"):
        engine.generate_diagnosis("Que s'est-il passé ?", top_k=5, session=session)

    session.add.assert_not_called()
    session.commit.assert_not_called()


def test_generate_diagnosis_forces_low_confidence_when_insufficient_evidence():
    results = _make_search_results()
    raw = _make_raw_diagnosis(
        evidence_indices=[1],
        confidence=DiagnosisConfidence.HIGH,
        insufficient_evidence=True,
    )
    engine, _, _ = _make_engine(results, raw_diagnosis=raw)

    diagnosis = engine.generate_diagnosis("Cause exacte ?", top_k=5, session=None)

    assert diagnosis.insufficient_evidence is True
    assert diagnosis.confidence == DiagnosisConfidence.LOW


def test_generate_diagnosis_persists_query_record():
    results = _make_search_results()
    raw = _make_raw_diagnosis(evidence_indices=[1])
    engine, _, _ = _make_engine(results, raw_diagnosis=raw)
    session = MagicMock()

    diagnosis = engine.generate_diagnosis("Analyse l'incident", top_k=3, session=session)

    session.add.assert_called_once()
    session.commit.assert_called_once()
    record = session.add.call_args.args[0]
    assert isinstance(record, QueryRecord)
    assert record.model == "fake-gemini"
    assert record.pipeline_type == DocumentType.LOGS
    assert record.query_type == QueryType.DIAGNOSIS
    assert record.question == "Analyse l'incident"
    assert record.contexts == [r.extract for r in results]
    assert record.answer is None
    assert record.diagnosis == diagnosis.diagnosis.model_dump(mode="json")


def test_ask_question_persists_query_record_and_returns_sources():
    results = _make_search_results()
    engine, _, _ = _make_engine(results, answer="Tout est rentré dans l'ordre.")
    session = MagicMock()

    response = engine.ask_question(
        "État du service ?",
        top_k=2,
        session=session,
        about_what=DocumentType.DOCS,
    )

    assert response.answer == "Tout est rentré dans l'ordre."
    assert response.sources == ["doc1_0", "doc1_1"]
    session.add.assert_called_once()
    session.commit.assert_called_once()
    record = session.add.call_args.args[0]
    assert isinstance(record, QueryRecord)
    assert record.pipeline_type == DocumentType.DOCS
    assert record.query_type == QueryType.TEXT
    assert record.contexts == [r.extract for r in results]
    assert record.answer == "Tout est rentré dans l'ordre."
    assert record.diagnosis is None
