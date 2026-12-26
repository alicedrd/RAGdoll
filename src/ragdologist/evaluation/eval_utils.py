import json
import tempfile
from collections import defaultdict
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, TypeAdapter
from sqlalchemy import Engine, StaticPool, create_engine
from sqlalchemy.orm import sessionmaker

from ragdologist.core.exceptions import EmptyFileParsingError, RetrievalEvalError
from ragdologist.models.registry.fts_record import FTSTableName
from ragdologist.services.parser.logs.log_parser import parse_log_file
from ragdologist.services.parser.logs.log_serializer import (
    serialize_log_metadata,
    serialize_log_to_embedding_text,
)
from ragdologist.services.retriever.bm25_retriever import BM25Retriever
from ragdologist.services.retriever.chromadb_retriever import ChromaDBRetriever
from ragdologist.services.retriever.rrf_retriever import RRFRetriever
from ragdologist.types import DocumentType


class HasTags(Protocol):
    tags: Sequence[str]


@dataclass(frozen=True)
class PreparedCorpus:
    record_ids: list[str]
    texts: list[str]
    metadatas: list[dict[str, Any]]


@dataclass(frozen=True)
class RetrievalEvalServices:
    bm25: BM25Retriever
    chroma: ChromaDBRetriever
    rrf: RRFRetriever
    engine: Engine


def load_golden_dataset[TModel: BaseModel](
    path: str | Path,
    model_cls: type[TModel],
) -> list[TModel]:
    """
    Loads and validates a JSON array or JSONL golden dataset of evaluation records.
    """
    file_path = Path(path)
    raw = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".jsonl":
        return [
            model_cls.model_validate_json(line)
            for line in raw.splitlines()
            if line.strip()
        ]
    return TypeAdapter(list[model_cls]).validate_json(raw)


def load_and_serialize_corpus(corpus_path: Path) -> PreparedCorpus:
    """
    Parses a JSONL log corpus, checks for record_ids alignment, then serializes it.
    """
    
    raw_corpus = corpus_path.read_text(encoding="utf-8")
    raw_lines = [line for line in raw_corpus.splitlines() if line.strip()]
    record_ids = [json.loads(line)["record_id"] for line in raw_lines]

    parsing_result = parse_log_file(raw_corpus)
    if parsing_result.nb_accepted == parsing_result.nb_rejected == 0:
        raise EmptyFileParsingError(filename=str(corpus_path))

    if (
        parsing_result.nb_rejected > 0
        or len(parsing_result.accepted_events) != len(record_ids)
    ):
        raise RetrievalEvalError(
            f"Corpus mismatch: {parsing_result.nb_rejected} rejected, "
            f"{len(parsing_result.accepted_events)} accepted vs {len(record_ids)} record_ids"
        )

    texts = [
        serialize_log_to_embedding_text(event)
        for event in parsing_result.accepted_events
    ]
    metadatas = [
        serialize_log_metadata(event) for event in parsing_result.accepted_events
    ]
    return PreparedCorpus(
        record_ids=record_ids,
        texts=texts,
        metadatas=metadatas,
    )


def init_all_temp_retrievers(
    doc_type: DocumentType,
    tmp_path: str,
    rrf_k: int = 60,
) -> RetrievalEvalServices:
    """
    Returns all services needed for evaluation:
    all retrievers and the SQLAlchemy engine to dispose it at eval end.
    """
    
    db_path = Path(tmp_path) / "evalsql.db"
    engine = create_engine(f"sqlite:///{db_path!s}")
    maker = sessionmaker(bind=engine)
    bm25 = BM25Retriever(doc_type=doc_type, sessionmaker=maker, table_name=FTSTableName.LOGS)

    chroma = ChromaDBRetriever(
        doc_type=doc_type,
        db_path=tmp_path,
        collection_name="eval",
    )
    rrf = RRFRetriever(
        retrievers=[bm25, chroma],
        k=rrf_k,
    )

    return RetrievalEvalServices(
        bm25=bm25,
        chroma=chroma,
        rrf=rrf,
        engine=engine,
    )


@contextmanager
def temp_retrievers_with_corpus(
    doc_type: DocumentType,
    corpus_path: Path,
    rrf_k: int = 60,
) -> Generator[RetrievalEvalServices]:
    """
    Inits retriever in RAM, make them ingest corpus 
    (RRFRetriever ensures the corpus gets ingested by both BM25 and ChromaDB retrievers),
    then disposes SQLite engine at the end.
    """
    
    corpus = load_and_serialize_corpus(corpus_path)
    with tempfile.TemporaryDirectory(prefix="eval_") as tmp_path:
        services = init_all_temp_retrievers(doc_type=doc_type, tmp_path=tmp_path, rrf_k=rrf_k)
        try:
            services.rrf.add_records(
                doc_id=str(uuid4()),
                record_ids=corpus.record_ids,
                records=corpus.texts,
                metadatas=corpus.metadatas,
            )
            yield services
        finally:
            services.engine.dispose()


def aggregate_by_tag[TTagged: HasTags, TMetric](
    results: Sequence[TTagged],
    aggregate_fn: Callable[[list[TTagged]], TMetric],
) -> dict[str, TMetric]:
    """
    Groups results owning a .tags attribute then applies aggregate_fn on them.
    """
    
    grouped: dict[str, list[TTagged]] = defaultdict(list)
    for res in results:
        for tag in res.tags:
            grouped[tag].append(res)

    return {
        tag: aggregate_fn(tag_results)
        for tag, tag_results in sorted(grouped.items())
    }


def mean_optional(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(mean(present), 3) if present else None


def rate_optional(values: Sequence[bool | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(sum(1 for v in present if v) / len(present), 3) if present else None


def save_json_report(payload: dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
