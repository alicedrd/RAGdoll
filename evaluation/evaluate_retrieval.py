import argparse
from collections.abc import Sequence
import json
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from uuid import uuid4

import chromadb
from pydantic import TypeAdapter
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from ragdoll.core.exceptions import EmptyFileParsingError, EvaluationError
from ragdoll.models.eval.eval_result import RetrievalEvalResult
from ragdoll.models.eval.golden_query import GoldenLogsQuery
from ragdoll.services.parser.logs.log_parser import parse_log_file
from ragdoll.services.parser.logs.log_serializer import (
    serialize_log_metadata,
    serialize_log_to_embedding_text,
)
from ragdoll.services.retriever.base_retriever import BaseRetriever
from ragdoll.services.retriever.bm25_retriever import BM25Retriever
from ragdoll.services.retriever.chromadb_retriever import ChromaDBRetriever
from ragdoll.services.retriever.rrf_retriever import RRFRetriever

TOP_K_FOR_EVAL = (2,3,5,10)

@dataclass(frozen=True)
class RetrievalEvalServices:
    bm25: BM25Retriever
    chroma: ChromaDBRetriever
    rrf: RRFRetriever
    engine: Engine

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
    retrievers: dict[str, RetrieverSummary]
    
    
### METRICS
def compute_recall(
    relevant: Sequence[str],
    retrieved: Sequence[str],
) -> float:
    """Computes the ratio of relevant elements within retrieved extracts. (Recall)"""
    if not relevant:
        return 0.0
    relevant_set = set(relevant)
    hits = relevant_set.intersection(retrieved)
    return len(hits) / len(relevant_set)


def compute_reciprocal_rank(
    relevant: Sequence[str],
    retrieved: Sequence[str],
) -> float:
    """Computes reciprocal rank (1/rank) of the first relevant element retrieved."""
    relevant_set = set(relevant)
    for rank, record_id in enumerate(retrieved, start=1):
        if record_id in relevant_set:
            return 1.0 / rank
    return 0.0

### EVALUATION CODE

def init_ram_retrievers(
    tmp_path: str,
    rrf_k: int = 60,
) -> RetrievalEvalServices:
    """
    Returns all services needed for evaluation:
    all retrievers and the SQLAlchemy engine to dispose it at eval end.
    """
    
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        # without StaticPool sqlite creates a DB for each new session
        poolclass=StaticPool,
    )
    maker = sessionmaker(bind=engine)
    bm25 = BM25Retriever(sessionmaker=maker)

    chroma = ChromaDBRetriever(
        db_path=tmp_path,
        collection_name="eval"
    )

    rrf = RRFRetriever(
        retrievers=[bm25, chroma],
        k=rrf_k,
    )

    return RetrievalEvalServices(
        bm25=bm25,
        chroma=chroma,
        rrf=rrf,
        engine=engine
    )

def evaluate_query(
    retriever: BaseRetriever,
    query: GoldenLogsQuery
) -> RetrievalEvalResult:
    search_results = retriever.search(
        query.query,
        nb_results=max(TOP_K_FOR_EVAL),
        metadata_filters=query.metadata_filters,
        start_time=query.start_time.timestamp() if query.start_time else None,
        end_time=query.end_time.timestamp() if query.end_time else None,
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

def aggregate_by_tag(
    results: list[RetrievalEvalResult],
) -> dict[str, AggregatedRetrievalMetrics]:
    grouped: dict[str, list[RetrievalEvalResult]] = defaultdict(list)
    for res in results:
        for tag in res.tags:
            grouped[tag].append(res)

    return {
        tag: aggregate_results(tag_results)
        for tag, tag_results in sorted(grouped.items())
    }
    
def evaluate_retrieval(corpus_path: Path, golden_dataset_path: Path):
    ### corpus parsing
    raw_corpus = corpus_path.read_text(encoding="utf-8")
    raw_lines = [line for line in raw_corpus.splitlines() if line.strip()]
    # parse_log_file isn't aware of record_id 
    # (this can't be added in normal conditions parsing due to record ids injection risks),
    # so i recover it manually
    record_ids = [json.loads(line)["record_id"] for line in raw_lines]

    parsing_result = parse_log_file(raw_corpus)
    if (parsing_result.nb_accepted == parsing_result.nb_rejected == 0):
        raise EmptyFileParsingError(filename=str(corpus_path))
    # if at least one event is rejected,
    # the record ids - log events mapping will be mismatched
    if parsing_result.nb_rejected > 0 or len(parsing_result.accepted_events) != len(record_ids):
        raise EvaluationError(
            f"Corpus mismatch: {parsing_result.nb_rejected} rejected, "
            f"{len(parsing_result.accepted_events)} accepted vs {len(record_ids)} record_ids"
        )
    
    ### corpus serializing
    texts = [serialize_log_to_embedding_text(event) for event in parsing_result.accepted_events]
    metadatas = [serialize_log_metadata(event) for event in parsing_result.accepted_events]
    
    ### golden dataset parsing
    raw_golden = golden_dataset_path.read_text("utf-8")
    golden_queries = TypeAdapter(list[GoldenLogsQuery]).validate_json(raw_golden)
    
    ### ingestion and evaluation
    results_by_retriever: dict[str, list[RetrievalEvalResult]] = {}
    with tempfile.TemporaryDirectory(prefix="eval_") as tmp_path:
        services = init_ram_retrievers(tmp_path=tmp_path)
        try:
            services.rrf.add_records(
                doc_id=str(uuid4()),
                record_ids=record_ids,
                records=texts,
                metadatas=metadatas
            )
            
            for retr_name, retr in zip(
                ["bm25", "chromadb", "rrf"],
                [services.bm25, services.chroma, services.rrf]
            ):
                results_by_retriever[retr_name] = [
                    evaluate_query(retr, q)
                    for q in golden_queries
                ]
        finally:
            services.engine.dispose()
            
    ### aggregation (global & by tag)
    return EvaluationSummary(
        top_k_values=TOP_K_FOR_EVAL,
        retrievers={
            name: RetrieverSummary(
                overall=aggregate_results(results),
                by_tag=aggregate_by_tag(results),
            )
            for name, results in results_by_retriever.items()
        },
    )

## SAVING AND PRETTY PRINT
def save_summary_json(summary: EvaluationSummary, output_path: Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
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


## RUNNER
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluates all implemented retrieval methods on the corpus and golden dataset provided."
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = evaluate_retrieval(
        corpus_path=args.corpus,
        golden_dataset_path=args.golden
    )
    print_summary(summary)
    if args.output:
        save_summary_json(summary=summary, output_path=args.output)

if __name__ == '__main__':
    main()