import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from ragdologist.evaluation.eval_utils import (
    aggregate_by_tag,
    load_golden_dataset,
    save_json_report,
    temp_retrievers_with_corpus,
)
from ragdologist.evaluation.models.golden_benchmark_record import GoldenBenchmarkRecord
from ragdologist.evaluation.models.retrieval_eval_result import RetrievalEvalResult
from ragdologist.evaluation.progress import make_progress
from ragdologist.services.retriever.base_retriever import BaseRetriever
from ragdologist.types import DocumentType

TOP_K_FOR_EVAL = (2, 3, 5, 10)


@dataclass(frozen=True)
class AggregatedRetrievalMetrics:
    count: int
    mean_recalls_at_k: dict[int, float]
    mrr: float


@dataclass(frozen=True)
class RetrieverSummary:
    overall: AggregatedRetrievalMetrics
    by_tag: dict[str, AggregatedRetrievalMetrics]


@dataclass(frozen=True)
class EvaluationSummary:
    top_k_values: tuple[int, ...]
    rrf_k: int
    retrievers: dict[str, RetrieverSummary]


def compute_recall(
    relevant: Sequence[str],
    retrieved: Sequence[str],
) -> float:
    if not relevant:
        return 0.0
    relevant_set = set(relevant)
    hits = relevant_set.intersection(retrieved)
    return len(hits) / len(relevant_set)


def compute_reciprocal_rank(
    relevant: Sequence[str],
    retrieved: Sequence[str],
) -> float:
    relevant_set = set(relevant)
    for rank, record_id in enumerate(retrieved, start=1):
        if record_id in relevant_set:
            return 1.0 / rank
    return 0.0


def evaluate_query(
    retriever: BaseRetriever,
    query: GoldenBenchmarkRecord,
) -> RetrievalEvalResult:
    c = query.expected_constraints
    search_results = retriever.search(
        query.question,
        nb_results=max(TOP_K_FOR_EVAL),
        metadata_filters=c.metadata_filters or None,
        start_time=c.start_time.timestamp() if c.start_time else None,
        end_time=c.end_time.timestamp() if c.end_time else None,
    )
    retrieved_ids = [r.record_id for r in search_results]

    recalls = {
        top_k: compute_recall(
            relevant=query.relevant_record_ids,
            retrieved=retrieved_ids[:top_k],
        )
        for top_k in TOP_K_FOR_EVAL
    }
    rr = compute_reciprocal_rank(
        relevant=query.relevant_record_ids,
        retrieved=retrieved_ids,
    )

    return RetrievalEvalResult(
        query_id=query.query_id,
        tags=query.tags,
        recalls_at_K=recalls,
        reciprocal_rank=rr,
    )


def aggregate_results(results: list[RetrievalEvalResult]) -> AggregatedRetrievalMetrics:
    return AggregatedRetrievalMetrics(
        count=len(results),
        mean_recalls_at_k={
            top_k: mean(r.recalls_at_K[top_k] for r in results)
            for top_k in TOP_K_FOR_EVAL
        },
        mrr=mean(r.reciprocal_rank for r in results),
    )


def evaluate_retrieval(
    corpus_path: Path,
    golden_dataset_path: Path,
    rrf_k: int = 60,
) -> EvaluationSummary:
    all_queries = load_golden_dataset(golden_dataset_path, GoldenBenchmarkRecord)
    # Recall@K and MRR are undefined when a query has 0 relevant logs (e.g., some insufficient_evidence cases).
    golden_queries = [q for q in all_queries if q.relevant_record_ids]
    skipped = len(all_queries) - len(golden_queries)
    if skipped:
        print(f"Skipping {skipped} query(ies) with empty relevant_record_ids.")
    results_by_retriever: dict[str, list[RetrievalEvalResult]] = {}

    with temp_retrievers_with_corpus(DocumentType.LOGS, corpus_path, rrf_k=rrf_k) as services:
        pairs = [
            ("bm25", services.bm25),
            ("chromadb", services.chroma),
            ("rrf", services.rrf),
        ]
        with make_progress() as progress:
            task_id = progress.add_task(
                "Evaluating retrieval", total=len(pairs) * len(golden_queries)
            )
            for retr_name, retr in pairs:
                progress.update(task_id, description=f"Retrieval ({retr_name})")
                retr_results: list[RetrievalEvalResult] = []
                for q in golden_queries:
                    retr_results.append(evaluate_query(retr, q))
                    progress.update(task_id, advance=1)
                results_by_retriever[retr_name] = retr_results

    return EvaluationSummary(
        top_k_values=TOP_K_FOR_EVAL,
        rrf_k=rrf_k,
        retrievers={
            name: RetrieverSummary(
                overall=aggregate_results(results),
                by_tag=aggregate_by_tag(results, aggregate_results),
            )
            for name, results in results_by_retriever.items()
        },
    )


def _format_row(
    name: str,
    metrics: AggregatedRetrievalMetrics,
    top_k_values: tuple[int, ...],
) -> str:
    recalls = " | ".join(
        f"R@{k}={metrics.mean_recalls_at_k[k]:.3f}"
        for k in top_k_values
    )
    return f"  {name:<10} (n={metrics.count:<2}) | MRR={metrics.mrr:.3f} | {recalls}"


def print_summary(summary: EvaluationSummary) -> None:
    print("\n=== Overall results ===")
    for name, retr_summary in summary.retrievers.items():
        print(_format_row(name, retr_summary.overall, summary.top_k_values))

    all_tags = sorted({
        tag
        for retr_summary in summary.retrievers.values()
        for tag in retr_summary.by_tag
    })

    print("\n=== Results by tag ===")
    for tag in all_tags:
        print(f"\n[{tag}]")
        for name, retr_summary in summary.retrievers.items():
            tag_metrics = retr_summary.by_tag.get(tag)
            if tag_metrics is not None:
                print(_format_row(name, tag_metrics, summary.top_k_values))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluates all implemented retrieval methods on the corpus and golden dataset provided."
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = evaluate_retrieval(
        corpus_path=args.corpus,
        golden_dataset_path=args.golden,
        rrf_k=args.rrf_k,
    )
    print_summary(summary)
    if args.output:
        save_json_report(asdict(summary), args.output)


if __name__ == "__main__":
    main()
