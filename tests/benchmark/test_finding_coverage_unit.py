import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from ragdologist.evaluation.finding_coverage import (
    FindingCoverageDraft,
    compute_finding_coverage,
    evaluate_finding_coverage,
)
from ragdologist.evaluation.models.diagnosis_eval_result import (
    FindingStatus,
    FindingVerdict,
)
from ragdologist.evaluation.ragas.diagnosis_ragas_evaluator import DiagnosisRagasEvaluator
from ragdologist.models.api.diagnosis import DiagnosisConfidence, IncidentDiagnosis


def _make_diagnosis(**overrides) -> IncidentDiagnosis:
    payload = {
        "summary": "orders-svc pool exhausted after traffic surge.",
        "affected_services": ["orders-svc"],
        "observations": ["DB pool timeout occurred on checkout."],
        "suspected_causes": ["Traffic spike"],
        "evidences": ["inc-scn-001-002"],
        "confidence": DiagnosisConfidence.HIGH,
        "insufficient_evidence": False,
    }
    payload.update(overrides)
    return IncidentDiagnosis(**payload)


def test_compute_finding_coverage_scoring():
    verdicts = [
        FindingVerdict(finding="f1", status=FindingStatus.COVERED, reason="Clearly stated."),
        FindingVerdict(finding="f2", status=FindingStatus.PARTIAL, reason="Missed error code."),
        FindingVerdict(finding="f3", status=FindingStatus.MISSING, reason="Omitted."),
    ]
    assert compute_finding_coverage(verdicts) == 0.5
    assert compute_finding_coverage([]) is None


def test_evaluate_finding_coverage_calls_structured_judge_at_temp_zero():
    gen = MagicMock()
    gen.generate_structured.return_value = FindingCoverageDraft(
        verdicts=[
            FindingVerdict(
                finding="Pool exhausted",
                status=FindingStatus.COVERED,
                reason="Stated in summary.",
            ),
            FindingVerdict(
                finding="Error code PSYCOPG2_POOL_TIMEOUT",
                status=FindingStatus.MISSING,
                reason="Exact error code not mentioned.",
            ),
        ]
    )

    score, verdicts = evaluate_finding_coverage(
        gen,
        question="What failed?",
        factual_diagnosis_text="orders-svc pool exhausted.",
        expected_findings=["Pool exhausted", "Error code PSYCOPG2_POOL_TIMEOUT"],
    )

    assert score == 0.5
    assert len(verdicts) == 2
    assert gen.generate_structured.call_args.kwargs["temperature"] == 0.0


def test_evaluator_skips_finding_coverage_on_insufficient_evidence():
    evaluator = DiagnosisRagasEvaluator.__new__(DiagnosisRagasEvaluator)
    faith = MagicMock()
    faith.ascore = AsyncMock(return_value=SimpleNamespace(value=1.0))
    evaluator.faithfulness = faith
    judge = MagicMock()
    evaluator.finding_judge = judge

    res = asyncio.run(
        evaluator.evaluate_diagnosis(
            question="Which commit SHA introduced the bug?",
            diagnosis=_make_diagnosis(insufficient_evidence=True),
            contexts=["No commit SHA in logs."],
            expected_findings=["Logs do not contain a commit SHA."],
            expected_insufficient_evidence=True,
        )
    )

    assert res.faithfulness == 1.0
    assert res.finding_coverage is None
    assert res.finding_verdicts is None
    assert res.insufficient_evidence_match is True
    judge.generate_structured.assert_not_called()
