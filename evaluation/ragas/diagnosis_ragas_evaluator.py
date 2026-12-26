import asyncio
import logging
import re
from dataclasses import dataclass

from ragas.metrics.collections import FactualCorrectness, Faithfulness

from ragdologist.models.api.diagnosis import DiagnosisConfidence, IncidentDiagnosis
from ragdologist.models.eval.eval_result import DiagnosisEvalResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeterministicDiagnosisMetrics:
    """
    Metrics computed deterministically,
    instead of Ragas calls.
    """
    # False if insufficient evidence is True,
    # but confidence is higher than LOW
    confidence_coherent: bool
    # False if at least one evidence is hallucinated
    # instead of being present in retrieved extracts sent to the LLM
    evidences_in_context: bool
    
    ## these metrics are optional, because they are only
    ## computable if ground truth is available
    ## for insufficient_evidence, confidence and affected_services
    insufficient_evidence_match: bool | None = None
    confidence_match: bool | None = None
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
    def __init__(self, eval_llm):
        self.faithfulness = Faithfulness(llm=eval_llm)
        # ABOUT RECALL MODE:
        # in our context (evaluating log diagnosis),
        # the model often adds true informations that may not be necessarily present
        # in golden dataset's ground truth,
        # that's why using default f1 mode for factualcorrectness overly punishes
        # the model for including too much details in its summary/observations.
        # instead, in recall mode, 1.00 = everything from ground truth is in summary/observations.
        # and since we already use Faitfulness to check everything in sum/obs is from the logs,
        # i decided to use recall mode here.
        # ABOUT HIGH ATOMICITY:
        self.factual_correctness = FactualCorrectness(llm=eval_llm, mode="recall", atomicity="high")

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
        
        # confidence is uncoherent if the evidence is insufficient,
        # but the diagnosis shows a medium or high confidence.
        # in practical, LOW confidence is enforced strictly in my code
        # in diagnosis generation when insufficient_evidence is True,
        # so this check have to be True on 100% of the diagnosis
        confidence_coherent = (
            not diagnosis.insufficient_evidence
            or diagnosis.confidence == DiagnosisConfidence.LOW
        )

        # False means the LLM hallucinated evidence extracts
        context_set = set(contexts)
        evidences_in_context = (
            all(ev in context_set for ev in diagnosis.evidences)
            if diagnosis.evidences
            else True
        )

        # checks coherence between the golden dataset's insufficient_evidence marker
        # and what the LLM responded
        insufficient_evidence_match: bool | None = None
        if expected_insufficient_evidence is not None:
            insufficient_evidence_match = (
                diagnosis.insufficient_evidence == expected_insufficient_evidence
            )

        # same check with confidence matching
        confidence_match: bool | None = None
        if expected_confidence is not None:
            confidence_match = diagnosis.confidence == expected_confidence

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
            confidence_coherent=confidence_coherent,
            evidences_in_context=evidences_in_context,
            insufficient_evidence_match=insufficient_evidence_match,
            confidence_match=confidence_match,
            affected_services_precision=services_precision,
            affected_services_recall=services_recall,
        )

    async def evaluate_diagnosis(
        self,
        question: str,
        diagnosis: IncidentDiagnosis,
        contexts: list[str],
        ground_truth: str | None = None,
        expected_affected_services: list[str] | None = None,
        expected_insufficient_evidence: bool | None = None,
        expected_confidence: DiagnosisConfidence | None = None,
    ) -> DiagnosisEvalResult:
        """
        Evaluates an IncidentDiagnosis and returns a DiagnosisEvalResult.
        FactualCorrectness is only evaluated if a ground turth is available.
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
        factual_score: float | None = None

        if factual_text.strip():
            tasks = []
            task_names = []

            # if contexts:
            #     tasks.append(
            #         self.faithfulness.ascore(
            #             user_input=question,
            #             response=factual_text,
            #             retrieved_contexts=contexts,
            #         )
            #     )
            #     task_names.append("faithfulness")

            if ground_truth and ground_truth.strip():
                tasks.append(
                    self.factual_correctness.ascore(
                        response=factual_text,
                        reference=ground_truth,
                    )
                )
                task_names.append("factual_correctness")

            if tasks:
                results = await asyncio.gather(*tasks)
                for name, res in zip(task_names, results):
                    if name == "faithfulness":
                        faith_score = res.value
                    elif name == "factual_correctness":
                        factual_score = res.value

        logger.info("[DiagnosisRagasEvaluator] Finished eval for diagnosis")

        return DiagnosisEvalResult(
            faithfulness=faith_score,
            factual_correctness=factual_score,
            confidence_coherent=det.confidence_coherent,
            evidences_in_context=det.evidences_in_context,
            insufficient_evidence_match=det.insufficient_evidence_match,
            confidence_match=det.confidence_match,
            affected_services_precision=det.affected_services_precision,
            affected_services_recall=det.affected_services_recall,
        )
