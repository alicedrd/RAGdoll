import asyncio
import logging
import re
from dataclasses import dataclass

from ragas.metrics.collections import Faithfulness

from ragdologist.evaluation.finding_coverage import evaluate_finding_coverage
from ragdologist.evaluation.models.diagnosis_eval_result import (
    DiagnosisEvalResult,
    FindingVerdict,
)
from ragdologist.models.api.diagnosis import DiagnosisConfidence, IncidentDiagnosis
from ragdologist.services.generator_llm.base_generator import BaseGenerator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeterministicDiagnosisMetrics:
    """
    Metrics computed deterministically,
    instead of Ragas calls.
    """
    
    ## these metrics are optional, because they are only
    ## computable if ground truth about "insufficient_evidence" 
    ## and/or "affected_services" is available
    insufficient_evidence_match: bool | None = None
    affected_services_precision: float | None = None
    affected_services_recall: float | None = None


def _normalize_service_name(name: str) -> str:
    """Normalise un nom de service pour éviter les faux négatifs de casse ou de séparateur."""
    return re.sub(r"[\s_]+", "-", name.strip().lower())


def _flatten_factual_diagnosis(diagnosis: IncidentDiagnosis) -> str:
    """
    Flattens some textual parts of the diagnosis for the resulting
    flattened text to be LLM-judge using Ragas.
    For now, I only evaluate on summary and observations 
    as suspected_causes are much more hypothetic productions and needs a separate
    evaluation for global Faithfulness to don't artifically decrease.
    """
    parts: list[str] = []
    if diagnosis.summary:
        parts.append(diagnosis.summary)
    if diagnosis.observations:
        parts.extend(diagnosis.observations)
    return "\n".join(parts)


class DiagnosisRagasEvaluator:
    def __init__(self, eval_llm, finding_judge: BaseGenerator | None = None):
        self.faithfulness = Faithfulness(llm=eval_llm)
        self.finding_judge = finding_judge

    @staticmethod
    def evaluate_deterministic(
        diagnosis: IncidentDiagnosis,
        contexts: list[str],
        expected_affected_services: list[str] | None = None,
        expected_insufficient_evidence: bool | None = None,
        expected_confidence: DiagnosisConfidence | None = None,
    ) -> DeterministicDiagnosisMetrics:
        """
        Purely deterministic Python checks, without Ragas calls :
        checks of internal coherence.
        """
        

        # checks coherence between the golden dataset's insufficient_evidence marker
        # and what the LLM responded
        insufficient_evidence_match: bool | None = None
        if expected_insufficient_evidence is not None:
            insufficient_evidence_match = (
                diagnosis.insufficient_evidence == expected_insufficient_evidence
            )

        # precision/recall regarding affected services (vs golden dataset ground truth)
        services_precision: float | None = None
        services_recall: float | None = None
        if expected_affected_services is not None:
            pred = {_normalize_service_name(s) for s in diagnosis.affected_services}
            expected = {_normalize_service_name(s) for s in expected_affected_services}

            if not pred and not expected:
                services_precision = 1.0
                services_recall = 1.0
            else:
                tp = len(pred & expected)
                services_precision = tp / len(pred) if pred else 0.0
                services_recall = tp / len(expected) if expected else 0.0

        return DeterministicDiagnosisMetrics(
            insufficient_evidence_match=insufficient_evidence_match,
            affected_services_precision=services_precision,
            affected_services_recall=services_recall,
        )

    async def evaluate_diagnosis(
        self,
        question: str,
        diagnosis: IncidentDiagnosis,
        contexts: list[str],
        ground_truth: str | None = None,
        expected_findings: list[str] | None = None,
        expected_affected_services: list[str] | None = None,
        expected_insufficient_evidence: bool | None = None,
        expected_confidence: DiagnosisConfidence | None = None,
    ) -> DiagnosisEvalResult:
        """
        Evaluates an IncidentDiagnosis and returns a DiagnosisEvalResult.
        FindingCoverage replaces Ragas FactualCorrectness and is skipped when
        expected_insufficient_evidence is True (abstention is checked deterministically).
        """
        logger.info(
            f"[DiagnosisRagasEvaluator] Evaluating diagnosis for query: {question}"
        )

        det = self.evaluate_deterministic(
            diagnosis=diagnosis,
            contexts=contexts,
            expected_affected_services=expected_affected_services,
            expected_insufficient_evidence=expected_insufficient_evidence,
            expected_confidence=expected_confidence,
        )

        factual_text = _flatten_factual_diagnosis(diagnosis)
        faith_score: float | None = None
        finding_coverage: float | None = None
        finding_verdicts: list[FindingVerdict] | None = None

        findings_list = expected_findings
        if findings_list is None and ground_truth and ground_truth.strip():
            findings_list = [line.strip() for line in ground_truth.splitlines() if line.strip()]

        if factual_text.strip():
            tasks = []
            task_names = []

            if contexts:
                tasks.append(
                    self.faithfulness.ascore(
                        user_input=question,
                        response=factual_text,
                        retrieved_contexts=contexts,
                    )
                )
                task_names.append("faithfulness")

            # Skip factual coverage on insufficient_evidence queries: abstention
            # is already scored deterministically via insufficient_evidence_match.
            if (
                self.finding_judge is not None
                and findings_list
                and expected_insufficient_evidence is not True
            ):
                tasks.append(
                    asyncio.to_thread(
                        evaluate_finding_coverage,
                        self.finding_judge,
                        question=question,
                        factual_diagnosis_text=factual_text,
                        expected_findings=findings_list,
                    )
                )
                task_names.append("finding_coverage")

            if tasks:
                results = await asyncio.gather(*tasks)
                for name, res in zip(task_names, results):
                    if name == "faithfulness":
                        faith_score = res.value
                    elif name == "finding_coverage":
                        finding_coverage, finding_verdicts = res

        logger.info("[DiagnosisRagasEvaluator] Finished eval for diagnosis")

        return DiagnosisEvalResult(
            faithfulness=faith_score,
            finding_coverage=finding_coverage,
            finding_verdicts=finding_verdicts,
            insufficient_evidence_match=det.insufficient_evidence_match,
            affected_services_precision=det.affected_services_precision,
            affected_services_recall=det.affected_services_recall,
        )
