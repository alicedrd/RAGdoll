import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from ragdoll.core.exceptions import DocNotFoundError, RetrieverIngestionError
from ragdoll.models.registry.fts_record import records_fts
from ragdoll.services.retriever.bm25_retriever import BM25Retriever


@pytest.fixture
def bm25_retriever() -> BM25Retriever:
    """
    Fournit un BM25Retriever fonctionnant sur une DB éphémère (en RAM).
    """
    
    engine = create_engine("sqlite:///:memory:")
    SessionLocal = sessionmaker(bind=engine, class_=Session)
    return BM25Retriever(sessionmaker=SessionLocal)

## Tests de BM25Retriever.tokenize()

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hello World!", "hello world"),
        ("error_code=500 at svc-auth.prod", "error_code 500 at svc-auth.prod"),
        ("...---_token_---...", "token"),
        ("!!! ???", ""),
        ("", ""),
    ],
)
def test_tokenize(raw: str, expected: str) -> None:
    assert BM25Retriever.tokenize(raw) == expected


## Tests de BM25Retriever.add_records()

def test_add_records_mismatched_lengths(bm25_retriever: BM25Retriever) -> None:
    with pytest.raises(RetrieverIngestionError):
        bm25_retriever.add_records(
            doc_id="doc-1",
            record_ids=["r1", "r2"],
            records=["seul texte"],
        )


def test_add_records_empty_list_skips_gracefully(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(doc_id="doc-empty", record_ids=[], records=[])
    results = bm25_retriever.search("anything")
    assert results == []


def test_add_records_stores_raw_and_tokenized(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(
        doc_id="doc-1",
        record_ids=["r1"],
        records=["ERROR: Connection_Failed!"],
    )
    with bm25_retriever._sessionmaker() as session:
        row = session.execute(select(records_fts)).mappings().one()

    assert row["doc_id"] == "doc-1"
    assert row["record_id"] == "r1"
    assert row["raw_text"] == "ERROR: Connection_Failed!"
    assert row["tokenized_text"] == "error connection_failed"


## Tests de BM25Retriever.search()

def test_search_returns_relevant_results_ordered(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(
        doc_id="doc-1",
        record_ids=["r1", "r2", "r3"],
        records=[
            "user login succeeded",
            "timeout error on db_primary.eu",
            "critical timeout error timeout error on db_primary.eu",
        ],
    )

    results = bm25_retriever.search("timeout error", nb_results=2)

    assert len(results) == 2
    assert results[0].record_id == "r3"  # plus d'occurrences -> meilleur score BM25
    assert results[1].record_id == "r2"
    assert results[0].doc_id == "doc-1"
    assert "timeout error" in results[0].extract


def test_search_preserves_log_punctuation_tokens(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(
        doc_id="doc-logs",
        record_ids=["r1", "r2"],
        records=[
            "service svc-auth.prod restarted",
            "service svc-billing.prod restarted",
        ],
    )

    results = bm25_retriever.search("svc-auth.prod", nb_results=5)

    assert len(results) == 1
    assert results[0].record_id == "r1"


def test_search_no_match_returns_empty(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(
        doc_id="doc-1",
        record_ids=["r1"],
        records=["routine healthcheck ok"],
    )

    assert bm25_retriever.search("nonexistent_token") == []


## Tests de BM25Retriever.del_doc()

def test_del_doc_removes_only_target_document(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(
        doc_id="doc-1",
        record_ids=["r1"],
        records=["alpha error log"],
    )
    bm25_retriever.add_records(
        doc_id="doc-2",
        record_ids=["r2"],
        records=["alpha error log"],
    )

    bm25_retriever.del_doc("doc-1")
    results = bm25_retriever.search("alpha", nb_results=5)

    assert len(results) == 1
    assert results[0].doc_id == "doc-2"
    assert results[0].record_id == "r2"


def test_del_doc_not_found_raises(bm25_retriever: BM25Retriever) -> None:
    with pytest.raises(DocNotFoundError):
        bm25_retriever.del_doc("unknown-doc")
