import argparse
import asyncio
import logging
import tempfile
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

from ragdologist.evaluation.eval_utils import (
    aggregate_by_tag,
    load_golden_dataset,
    mean_optional,
    temp_retrievers_with_corpus,
    rate_optional,
    save_json_report,
)
from ragdologist.evaluation.evaluate_logs_retrieval import compute_recall
from ragdologist.evaluation.ragas.evaluator_llm import get_evaluator_llm
from ragdologist.core.config import get_settings
from ragdologist.core.exceptions import (
    MissingSettingsError,
    RemoteFailureError,
    ServiceOverloadError,
)
from ragdologist.models.api.diagnosis import DiagnosisConfidence
from ragdologist.models.api.search import SearchResElement
from ragdologist.evaluation.models.diagnosis_eval_result import DiagnosisEvalResult
from ragdologist.evaluation.models.golden_benchmark_record import GoldenBenchmarkRecord
from ragdologist.evaluation.progress import make_progress
from ragdologist.models.registry.fts_record import FTSTableName
from ragdologist.services.context_builder import ContextBuilder
from ragdologist.services.generator_llm import get_generator
from ragdologist.services.generator_llm.retry_policy import global_retry_policy
from ragdologist.services.rag import RagEngine
from ragdologist.services.retriever import get_retriever
from ragdologist.types import DocumentType

from .ragas.diagnosis_ragas_evaluator import DiagnosisRagasEvaluator

TOP_K_FOR_EVAL = 5

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DiagnosisCaseResult:
    query_id: str
    case: GoldenBenchmarkRecord
    diagnosis: dict[str, Any]
    used_record_ids: list[str]
    used_extracts: list[str]
    agent_trace: list[dict[str, Any]] | None
    tags: list[str]
    result: DiagnosisEvalResult


@dataclass(frozen=True)
class AggregatedDiagnosisMetrics:
    count: int
    mean_faithfulness: float | None
    mean_finding_coverage: float | None
    mean_evidence_recall: float | None
    mean_affected_services_precision: float | None
    mean_affected_services_recall: float | None
    insufficient_evidence_match_rate: float | None


@dataclass(frozen=True)
class DiagnosisEvaluationSummary:
    overall: AggregatedDiagnosisMetrics
    by_tag: dict[str, AggregatedDiagnosisMetrics]
    cases: list[DiagnosisCaseResult]


async def evaluate_golden_diagnoses(
    cases: list[GoldenBenchmarkRecord],
    rag_engine: RagEngine,
    evaluator: DiagnosisRagasEvaluator | None,
    max_concurrency: int = 4,
    delay_seconds: float = 0.0,
) -> list[DiagnosisCaseResult]:
    semaphore = asyncio.Semaphore(max_concurrency)

    async def _eval_one(case: GoldenBenchmarkRecord) -> DiagnosisCaseResult:
        c = case.expected_constraints
        reference_text = (
            "\n".join(case.expected_findings) if case.expected_findings else None
        )
        async with semaphore:
            @global_retry_policy
            async def _run_diagnosis(case: GoldenBenchmarkRecord):
                return await asyncio.to_thread(
                    rag_engine.generate_diagnosis,
                    question=case.question,
                    top_k=TOP_K_FOR_EVAL,
                    session=None,
                    metadata_filters=c.metadata_filters or None,
                    start_time=c.start_time.timestamp() if c.start_time else None,
                    end_time=c.end_time.timestamp() if c.end_time else None,
                )

            @global_retry_policy
            async def _run_eval(case: GoldenBenchmarkRecord, output, contexts: list[str]):
                assert evaluator is not None
                return await evaluator.evaluate_diagnosis(
                    question=case.question,
                    diagnosis=output.diagnosis,
                    contexts=contexts,
                    expected_findings=case.expected_findings,
                    expected_affected_services=case.expected_affected_services,
                    expected_insufficient_evidence=case.expected_insufficient_evidence,
                    expected_confidence=None,
                )

            output = await _run_diagnosis(case)
            formatted_contexts = [
                ContextBuilder._format_search_result(idx, r)
                for idx, r in enumerate(output.used_results)
            ]
            logger.debug(f'[Golden eval] Diagnosis received : {output.diagnosis.model_dump(mode="json")}')
            used_record_ids = [r.record_id for r in output.used_results]
            evidence_recall = (
                compute_recall(
                    relevant=case.relevant_record_ids,
                    retrieved=used_record_ids,
                )
                if case.relevant_record_ids
                else None
            )
            if evaluator is not None:
                result = await _run_eval(case, output, formatted_contexts)
                result = result.model_copy(update={"evidence_recall": evidence_recall})
            else:
                det = DiagnosisRagasEvaluator.evaluate_deterministic(
                    diagnosis=output.diagnosis,
                    contexts=formatted_contexts,
                    expected_affected_services=case.expected_affected_services,
                    expected_insufficient_evidence=case.expected_insufficient_evidence,
                    expected_confidence=None,
                )
                result = DiagnosisEvalResult(
                    evidence_recall=evidence_recall,
                    insufficient_evidence_match=det.insufficient_evidence_match,
                    affected_services_precision=det.affected_services_precision,
                    affected_services_recall=det.affected_services_recall,
                )
            await asyncio.sleep(delay_seconds)
            return DiagnosisCaseResult(
                query_id=case.query_id,
                case=case,
                diagnosis=output.diagnosis.model_dump(mode="json"),
                used_record_ids=used_record_ids,
                used_extracts=[r.extract for r in output.used_results],
                agent_trace=output.agent_trace,
                tags=case.tags,
                result=result,
            )

    order = {case.query_id: idx for idx, case in enumerate(cases)}
    results: list[DiagnosisCaseResult] = []
    tasks = [asyncio.create_task(_eval_one(case)) for case in cases]
    with make_progress() as progress:
        task_id = progress.add_task("Evaluating diagnoses", total=len(tasks))
        for coro in asyncio.as_completed(tasks):
            res = await coro
            results.append(res)
            progress.update(
                task_id, advance=1, description=f"Diagnoses ({res.query_id})"
            )
    results.sort(key=lambda r: order[r.query_id])
    return results


def aggregate_diagnosis_results(
    case_results: list[DiagnosisCaseResult],
) -> AggregatedDiagnosisMetrics:
    items = [c.result for c in case_results]
    return AggregatedDiagnosisMetrics(
        count=len(items),
        mean_faithfulness=mean_optional([r.faithfulness for r in items]),
        mean_finding_coverage=mean_optional([r.finding_coverage for r in items]),
        mean_evidence_recall=mean_optional([r.evidence_recall for r in items]),
        mean_affected_services_precision=mean_optional(
            [r.affected_services_precision for r in items]
        ),
        mean_affected_services_recall=mean_optional(
            [r.affected_services_recall for r in items]
        ),
        insufficient_evidence_match_rate=rate_optional(
            [r.insufficient_evidence_match for r in items]
        ),
    )


def _fmt(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "n/a"


def _format_diagnosis_row(label: str, metrics: AggregatedDiagnosisMetrics) -> str:
    return (
        f"  {label:<18} (n={metrics.count:<2}) | "
        f"Faith={_fmt(metrics.mean_faithfulness)} | "
        f"Cov={_fmt(metrics.mean_finding_coverage)} | "
        f"EvRec={_fmt(metrics.mean_evidence_recall)} | "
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
        flag_str = f"  [!] {', '.join(flags)}" if flags else ""
        print(
            f"  {item.query_id:<8} | Faith={_fmt(res.faithfulness)} | "
            f"Cov={_fmt(res.finding_coverage)} | "
            f"EvRec={_fmt(res.evidence_recall)}{flag_str}"
        )


def serialize_diagnosis_summary(summary: DiagnosisEvaluationSummary) -> dict[str, Any]:
    return {
        "overall": asdict(summary.overall),
        "by_tag": {tag: asdict(m) for tag, m in summary.by_tag.items()},
        "cases": [
            {
                "query_id": item.query_id,
                "case": item.case.model_dump(mode="json"),
                "diagnosis": item.diagnosis,
                "used_record_ids": item.used_record_ids,
                "used_extracts": item.used_extracts,
                **(
                    {"agent_trace": item.agent_trace}
                    if item.agent_trace is not None
                    else {}
                ),
                "result": item.result.model_dump(mode="json"),
            }
            for item in summary.cases
        ],
    }


async def run_golden_eval(
    corpus_path: Path,
    dataset_path: Path,
    output_path: Path,
    max_concurrency: int = 4,
    delay_seconds: float = 0.0,
    enable_agent: bool | None = None,
    skip_ragas: bool = False,
    max_queries: int | None = None,
) -> None:
    settings = get_settings()
    if not skip_ragas and settings.ragas_llm is None:
        raise MissingSettingsError(
            "cannot run Ragas evaluation if ragas_llm settings are missing"
        )

    cases = load_golden_dataset(dataset_path, GoldenBenchmarkRecord)
    if max_queries is not None:
        cases = cases[:max_queries]
    if not cases:
        logger.info("[Golden eval] Empty dataset, nothing to evaluate.")
        return

    logger.info(
        f"[Golden eval] Starting evaluation process with agent "
        f"{'enabled' if enable_agent else 'disabled'} "
        f"(ragas={'skipped' if skip_ragas else 'enabled'})"
    )
    with (
        temp_retrievers_with_corpus(DocumentType.LOGS, corpus_path) as services,
        tempfile.TemporaryDirectory(prefix="eval_docs_") as docs_tmp_path,
    ):
        maker = sessionmaker(bind=services.engine)
        # Keep docs_retriever isolated from persistent local ChromaDB storage
        # during log-only benchmark evaluations.
        docs_retriever = get_retriever(
            doc_type=DocumentType.DOCS,
            retriever_type=settings.docs_retriever_type,
            db_path=docs_tmp_path,
            collection_name="eval_docs",
            sessionmaker=maker,
            fts_table_name=FTSTableName.DOCS,
        )
        generator = get_generator(settings.rag_llm)
        rag_engine = RagEngine(
            log_retriever=services.rrf,
            docs_retriever=docs_retriever,
            generator=generator,
            context_token_limit=settings.context_limit,
            agent_enabled=(enable_agent if enable_agent is not None else settings.agent_enabled),
            max_agent_loop_iterations=settings.agent_loop_max_iterations
        )

        evaluator: DiagnosisRagasEvaluator | None = None
        if not skip_ragas:
            assert settings.ragas_llm is not None
            eval_llm = get_evaluator_llm(settings.ragas_llm)
            if settings.manual_judge_llm is not None:
                finding_judge = get_generator(settings.manual_judge_llm)
                logger.info(
                    "[Golden eval] FindingCoverage judge: manual_judge_llm (%s)",
                    finding_judge.get_model_name(),
                )
            else:
                finding_judge = generator
                logger.warning(
                    "[Golden eval] manual_judge_llm is unset; falling back to rag_llm (%s) "
                    "for FindingCoverage judging.",
                    finding_judge.get_model_name(),
                )
            evaluator = DiagnosisRagasEvaluator(eval_llm=eval_llm, finding_judge=finding_judge)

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
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        description="Evaluates diagnosis pipeline on the provided golden dataset."
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument(
        "--use-agent",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        default=False,
        help="Compute only deterministic metrics (skip Ragas LLM calls).",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Evaluate only the first N queries (for quick smoke tests).",
    )
    args = parser.parse_args()

    asyncio.run(
        run_golden_eval(
            corpus_path=args.corpus,
            dataset_path=args.golden,
            output_path=args.output,
            max_concurrency=args.max_concurrency,
            delay_seconds=args.delay,
            enable_agent=args.use_agent,
            skip_ragas=args.skip_ragas,
            max_queries=args.max_queries,
        )
    )


if __name__ == "__main__":
    main()
