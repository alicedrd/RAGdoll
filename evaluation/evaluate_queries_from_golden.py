import argparse
import asyncio
from calendar import c
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from google.genai.errors import ServerError
from pydantic import BaseModel
from sqlalchemy.orm import sessionmaker
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from evaluation.eval_utils import (
    aggregate_by_tag,
    load_golden_dataset,
    mean_optional,
    ram_retrievers_with_corpus,
    rate_optional,
    save_json_report,
)
from evaluation.ragas.evaluator_llm import get_evaluator_llm
from ragdoll.core.config import get_settings
from ragdoll.core.exceptions import (
    MissingSettingsError,
    RemoteFailureError,
    ServiceOverloadError,
)
from ragdoll.models.api.diagnosis import DiagnosisConfidence
from ragdoll.models.api.search import SearchResElement
from ragdoll.models.eval.eval_result import DiagnosisEvalResult
from ragdoll.models.registry.fts_record import FTSTableName
from ragdoll.services.generator_llm import get_generator
from ragdoll.services.rag import RagEngine
from ragdoll.services.retriever import get_retriever

from .ragas.diagnosis_ragas_evaluator import DiagnosisRagasEvaluator

TOP_K_FOR_EVAL = 5

logger = logging.getLogger(__name__)


class GoldenDatasetCase(BaseModel):
    query_id: str
    query: str
    metadata_filters: dict[str, Any] | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    relevant_record_ids: list[str] = []
    ground_truth: str | None = None
    tags: list[str] = []

    # optional fields for deterministic metrics
    # checking matches with golden dataset
    expected_affected_services: list[str] | None = None
    expected_insufficient_evidence: bool | None = None
    expected_confidence: DiagnosisConfidence | None = None


@dataclass(frozen=True)
class DiagnosisCaseResult:
    query_id: str
    case: GoldenDatasetCase
    used_extracts: list[str]
    tags: list[str]
    result: DiagnosisEvalResult


@dataclass(frozen=True)
class AggregatedDiagnosisMetrics:
    count: int
    mean_faithfulness: float | None
    mean_factual_correctness: float | None
    mean_affected_services_precision: float | None
    mean_affected_services_recall: float | None
    confidence_coherent_rate: float | None
    evidences_in_context_rate: float | None
    insufficient_evidence_match_rate: float | None
    confidence_match_rate: float | None


@dataclass(frozen=True)
class DiagnosisEvaluationSummary:
    overall: AggregatedDiagnosisMetrics
    by_tag: dict[str, AggregatedDiagnosisMetrics]
    cases: list[DiagnosisCaseResult]


async def evaluate_golden_diagnoses(
    cases: list[GoldenDatasetCase],
    rag_engine: RagEngine,
    evaluator: DiagnosisRagasEvaluator,
    max_concurrency: int = 1,
    delay_seconds: float = 16.0,
) -> list[DiagnosisCaseResult]:
    semaphore = asyncio.Semaphore(max_concurrency)

    async def _eval_one(case: GoldenDatasetCase) -> DiagnosisCaseResult:
        async with semaphore:
            # auto retry using tenacity :
            # on Free Tier (and maybe even on higher tiers, I don't know)
            # I used to get a LOT of 503 because of high demand,
            # so I implemented an automatic retry policy
            retry_policy = retry(
                reraise=True,
                stop=stop_after_attempt(5),
                wait=wait_exponential(multiplier=1, min=30, max=120),
                retry=retry_if_exception_type((ServiceOverloadError, RemoteFailureError, ServerError)),
                before_sleep=before_sleep_log(logger, logging.WARNING),
            )
            
            @retry_policy
            async def _run_diagnosis(case: GoldenDatasetCase):
                return await asyncio.to_thread(
                    rag_engine.generate_diagnosis,
                    question=case.query,
                    top_k=TOP_K_FOR_EVAL,
                    session=None,
                    metadata_filters=case.metadata_filters,
                    start_time=case.start_time.timestamp() if case.start_time else None,
                    end_time=case.end_time.timestamp() if case.end_time else None,
                )

            @retry_policy
            async def _run_eval(case: GoldenDatasetCase, output):
                return await evaluator.evaluate_diagnosis(
                    question=case.query,
                    diagnosis=output.diagnosis,
                    contexts=[r.extract for r in output.used_results],
                    ground_truth=case.ground_truth,
                    expected_affected_services=case.expected_affected_services,
                    expected_insufficient_evidence=case.expected_insufficient_evidence,
                    expected_confidence=case.expected_confidence,
            )
            
            output = await _run_diagnosis(case)
            logger.debug(f'[Golden eval] Diagnosis received : {output.diagnosis.model_dump(mode="json")}')
            result = await _run_eval(case, output)
            await asyncio.sleep(delay_seconds)
            return DiagnosisCaseResult(
                query_id=case.query_id,
                case=case,
                used_extracts=[r.extract for r in output.used_results],
                tags=case.tags,
                result=result,
            )

    return await asyncio.gather(*[_eval_one(case) for case in cases])


def aggregate_diagnosis_results(
    case_results: list[DiagnosisCaseResult],
) -> AggregatedDiagnosisMetrics:
    items = [c.result for c in case_results]
    return AggregatedDiagnosisMetrics(
        count=len(items),
        mean_faithfulness=mean_optional([r.faithfulness for r in items]),
        mean_factual_correctness=mean_optional([r.factual_correctness for r in items]),
        mean_affected_services_precision=mean_optional(
            [r.affected_services_precision for r in items]
        ),
        mean_affected_services_recall=mean_optional(
            [r.affected_services_recall for r in items]
        ),
        confidence_coherent_rate=rate_optional([r.confidence_coherent for r in items]),
        evidences_in_context_rate=rate_optional([r.evidences_in_context for r in items]),
        insufficient_evidence_match_rate=rate_optional(
            [r.insufficient_evidence_match for r in items]
        ),
        confidence_match_rate=rate_optional([r.confidence_match for r in items]),
    )


def _fmt(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "n/a"


def _format_diagnosis_row(label: str, metrics: AggregatedDiagnosisMetrics) -> str:
    return (
        f"  {label:<18} (n={metrics.count:<2}) | "
        f"Faith={_fmt(metrics.mean_faithfulness)} | "
        f"Fact={_fmt(metrics.mean_factual_correctness)} | "
        f"ConfCoh={_fmt(metrics.confidence_coherent_rate)} | "
        f"EvInCtx={_fmt(metrics.evidences_in_context_rate)}"
    )


def print_diagnosis_summary(summary: DiagnosisEvaluationSummary) -> None:
    print("\n=== Overall results ===")
    print(_format_diagnosis_row("overall", summary.overall))

    if summary.by_tag:
        print("\n=== Results by tag ===")
        for tag, metrics in summary.by_tag.items():
            print(_format_diagnosis_row(tag, metrics))

    print("\n=== Cases ===")
    for item in summary.cases:
        res = item.result
        flags = []
        if not res.confidence_coherent:
            flags.append("confidence_incoherent")
        if not res.evidences_in_context:
            flags.append("evidences_out_of_context")
        flag_str = f"  [!] {', '.join(flags)}" if flags else ""
        print(
            f"  {item.query_id:<8} | Faith={_fmt(res.faithfulness)} | "
            f"Fact={_fmt(res.factual_correctness)}{flag_str}"
        )


def serialize_diagnosis_summary(summary: DiagnosisEvaluationSummary) -> dict[str, Any]:
    return {
        "overall": asdict(summary.overall),
        "by_tag": {tag: asdict(m) for tag, m in summary.by_tag.items()},
        "cases": [
            {
                "query_id": item.query_id,
                "case": item.case.model_dump(mode="json"),
                "used_extracts": item.used_extracts,
                "result": item.result.model_dump(mode="json"),
            }
            for item in summary.cases
        ],
    }


async def run_golden_eval(
    corpus_path: Path,
    dataset_path: Path,
    output_path: Path,
    max_concurrency: int = 1,
    delay_seconds: float = 16.0,
) -> None:
    settings = get_settings()
    if settings.eval_llm is None:
        raise MissingSettingsError(
            "cannot run Ragas evaluation if evaluator LLM settings are missing"
        )

    cases = load_golden_dataset(dataset_path, GoldenDatasetCase)
    if not cases:
        logger.info("[Golden eval] Empty dataset, nothing to evaluate.")
        return

    with ram_retrievers_with_corpus(corpus_path) as services:
        maker = sessionmaker(bind=services.engine)
        docs_retriever = get_retriever(
            settings.docs_retriever_type,
            db_path=settings.docs_retriever_db_path,
            collection_name=settings.docs_retriever_collection_name,
            sessionmaker=maker,
            fts_table_name=FTSTableName.DOCS,
        )
        generator = get_generator(settings.rag_llm)
        rag_engine = RagEngine(
            log_retriever=services.rrf,
            docs_retriever=docs_retriever,
            generator=generator,
            context_token_limit=settings.context_limit,
        )

        eval_llm = get_evaluator_llm(settings.eval_llm)
        evaluator = DiagnosisRagasEvaluator(eval_llm=eval_llm)

        results = await evaluate_golden_diagnoses(
            cases=cases,
            rag_engine=rag_engine,
            evaluator=evaluator,
            max_concurrency=max_concurrency,
            delay_seconds=delay_seconds,
        )

    summary = DiagnosisEvaluationSummary(
        overall=aggregate_diagnosis_results(results),
        by_tag=aggregate_by_tag(results, aggregate_diagnosis_results),
        cases=results,
    )
    print_diagnosis_summary(summary)
    save_json_report(serialize_diagnosis_summary(summary), output_path)


def main() -> None:
    logging.basicConfig(level=logging.DEBUG)
    parser = argparse.ArgumentParser(
        description="Evaluates diagnosis pipeline on the provided golden dataset."
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--delay", type=float, default=16.0)
    args = parser.parse_args()

    asyncio.run(
        run_golden_eval(
            corpus_path=args.corpus,
            dataset_path=args.golden,
            output_path=args.output,
            max_concurrency=args.max_concurrency,
            delay_seconds=args.delay,
        )
    )


if __name__ == "__main__":
    main()
