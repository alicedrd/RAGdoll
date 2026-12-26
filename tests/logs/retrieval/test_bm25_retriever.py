import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from ragdologist.core.exceptions import DocNotFoundError, RetrieverIngestionError, RetrieverSearchError
from ragdologist.models.registry.fts_record import FTSTableName, get_records_fts_table
from ragdologist.services.retriever.bm25_retriever import BM25Retriever


@pytest.fixture
def bm25_retriever() -> BM25Retriever:
    """
    Fournit un BM25Retriever fonctionnant sur une DB éphémère (en RAM).
    """
    
    engine = create_engine("sqlite:///:memory:")
    SessionLocal = sessionmaker(bind=engine, class_=Session)
    return BM25Retriever(sessionmaker=SessionLocal, table_name=FTSTableName.LOGS)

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
        table = get_records_fts_table(FTSTableName.LOGS)
        row = session.execute(select(table)).mappings().one()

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
        
## Tests sur metadata filters
def test_search_filters_single_and_multiple_metadata_keys(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(
        doc_id="doc-logs",
        record_ids=["rec-prod-err", "rec-staging-err", "rec-prod-info"],
        records=[
            "timeout on auth service",
            "timeout on auth service",
            "timeout on auth service",
        ],
        metadatas=[
            {"env": "prod", "level": "ERROR"},
            {"env": "staging", "level": "ERROR"},
            {"env": "prod", "level": "INFO"},
        ],
    )

    # Filtre simple : ne doit remonter que les logs en prod
    res_prod = bm25_retriever.search("timeout", nb_results=10, metadata_filters={"env": "prod"})
    assert {r.record_id for r in res_prod} == {"rec-prod-err", "rec-prod-info"}

    # Filtre combiné (AND) : ne doit remonter qu'un seul log
    res_exact = bm25_retriever.search(
        "timeout",
        nb_results=10,
        metadata_filters={"env": "prod", "level": "ERROR"},
    )
    assert [r.record_id for r in res_exact] == ["rec-prod-err"]


def test_search_filters_supports_int_and_bool_values(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(
        doc_id="doc-http",
        record_ids=["rec-500-retry", "rec-500-no-retry", "rec-404"],
        records=[
            "request failed on gateway",
            "request failed on gateway",
            "request failed on gateway",
        ],
        metadatas=[
            {"status": 500, "retryable": True},
            {"status": 500, "retryable": False},
            {"status": 404, "retryable": False},
        ],
    )

    res = bm25_retriever.search(
        "request failed",
        nb_results=10,
        metadata_filters={"status": 500, "retryable": True},
    )
    assert [r.record_id for r in res] == ["rec-500-retry"]


def test_search_filters_without_matching_metadata_returns_empty(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(
        doc_id="doc-1",
        record_ids=["rec-1"],
        records=["database connection lost"],
        metadatas=[{"env": "dev"}],
    )

    res = bm25_retriever.search("database", nb_results=5, metadata_filters={"env": "prod"})
    assert res == []


def test_search_without_metadatas_still_works(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(
        doc_id="doc-no-meta",
        record_ids=["rec-1"],
        records=["cache miss on user session"],
    )

    res = bm25_retriever.search("cache miss", nb_results=5)
    assert [r.record_id for r in res] == ["rec-1"]


def test_add_records_raises_when_metadatas_length_mismatch(bm25_retriever: BM25Retriever) -> None:
    with pytest.raises(RetrieverIngestionError):
        bm25_retriever.add_records(
            doc_id="doc-bad",
            record_ids=["rec-1", "rec-2"],
            records=["log one", "log two"],
            metadatas=[{"env": "prod"}],
        )


@pytest.mark.parametrize("bad_key", ["env.sub", "env-name", "a; DROP TABLE records_fts", ""])
def test_search_raises_on_invalid_metadata_filter_key(bm25_retriever: BM25Retriever, bad_key: str) -> None:
    bm25_retriever.add_records(
        doc_id="doc-1",
        record_ids=["rec-1"],
        records=["kernel panic"],
        metadatas=[{"env": "prod"}],
    )

    with pytest.raises(RetrieverSearchError):
        bm25_retriever.search("kernel", metadata_filters={bad_key: "prod"})


def test_search_filters_with_list_values(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(
        doc_id="doc-logs",
        record_ids=["rec-err", "rec-crit", "rec-info"],
        records=[
            "timeout on auth service",
            "timeout on auth service",
            "timeout on auth service",
        ],
        metadatas=[
            {"level": "ERROR", "env": "prod"},
            {"level": "CRITICAL", "env": "prod"},
            {"level": "INFO", "env": "prod"},
        ],
    )

    res = bm25_retriever.search(
        "timeout",
        nb_results=10,
        metadata_filters={"level": ["ERROR", "CRITICAL"]},
    )
    assert {r.record_id for r in res} == {"rec-err", "rec-crit"}


def test_search_filters_combines_list_and_scalar(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(
        doc_id="doc-logs",
        record_ids=["rec-1", "rec-2", "rec-3"],
        records=[
            "timeout on gateway",
            "timeout on gateway",
            "timeout on gateway",
        ],
        metadatas=[
            {"level": "ERROR", "env": "prod"},
            {"level": "CRITICAL", "env": "staging"},
            {"level": "INFO", "env": "prod"},
        ],
    )

    res = bm25_retriever.search(
        "timeout",
        nb_results=10,
        metadata_filters={"level": ["ERROR", "CRITICAL"], "env": "prod"},
    )
    assert [r.record_id for r in res] == ["rec-1"]


def test_search_raises_on_empty_metadata_filter_list(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(
        doc_id="doc-1",
        record_ids=["rec-1"],
        records=["kernel panic"],
        metadatas=[{"env": "prod"}],
    )

    with pytest.raises(RetrieverSearchError):
        bm25_retriever.search("kernel", metadata_filters={"env": []})


@pytest.mark.parametrize(
    "bad_value",
    [
        {"nested": "dict"},      # dict direct non supporté
        [{"nested": "dict"}],    # élément invalide dans la liste
        ["prod", None],          # None dans la liste
        None,                    # None direct
    ],
)
def test_search_raises_on_invalid_metadata_filter_value_type(
    bm25_retriever: BM25Retriever,
    bad_value: object,
) -> None:
    bm25_retriever.add_records(
        doc_id="doc-1",
        record_ids=["rec-1"],
        records=["kernel panic"],
        metadatas=[{"env": "prod"}],
    )

    with pytest.raises(RetrieverSearchError):
        bm25_retriever.search("kernel", metadata_filters={"env": bad_value})  # type: ignore[dict-item]

## Tests sur filtrage temporel
## Tests sur le filtrage temporel (start_time / end_time)

def test_search_filters_by_time_range(bm25_retriever: BM25Retriever) -> None:
    bm25_retriever.add_records(
        doc_id="doc-time",
        record_ids=["rec-old", "rec-mid", "rec-new"],
        records=[
            "timeout on auth service",
            "timeout on auth service",
            "timeout on auth service",
        ],
        metadatas=[
            {"timestamp": 1000.0},
            {"timestamp": 2000.0},
            {"timestamp": 3000.0},
        ],
    )

    # start_time seul (inclusif)
    res_start = bm25_retriever.search("timeout", nb_results=10, start_time=2000.0)
    assert {r.record_id for r in res_start} == {"rec-mid", "rec-new"}

    # end_time seul (inclusif)
    res_end = bm25_retriever.search("timeout", nb_results=10, end_time=2000.0)
    assert {r.record_id for r in res_end} == {"rec-old", "rec-mid"}

    # Plage complète [start_time, end_time]
    res_range = bm25_retriever.search(
        "timeout", nb_results=10, start_time=1500.0, end_time=2500.0
    )
    assert [r.record_id for r in res_range] == ["rec-mid"]

    # Date exacte (start_time == end_time)
    res_exact = bm25_retriever.search(
        "timeout", nb_results=10, start_time=2000.0, end_time=2000.0
    )
    assert [r.record_id for r in res_exact] == ["rec-mid"]


def test_search_filters_combines_time_range_and_metadata(
    bm25_retriever: BM25Retriever,
) -> None:
    bm25_retriever.add_records(
        doc_id="doc-time-meta",
        record_ids=["rec-1", "rec-2", "rec-3"],
        records=[
            "timeout on gateway",
            "timeout on gateway",
            "timeout on gateway",
        ],
        metadatas=[
            {"timestamp": 1000.0, "env": "prod"},
            {"timestamp": 2000.0, "env": "staging"},
            {"timestamp": 2000.0, "env": "prod"},
        ],
    )

    res = bm25_retriever.search(
        "timeout",
        nb_results=10,
        metadata_filters={"env": "prod"},
        start_time=1500.0,
        end_time=2500.0,
    )
    assert [r.record_id for r in res] == ["rec-3"]


def test_search_filters_time_range_no_match_returns_empty(
    bm25_retriever: BM25Retriever,
) -> None:
    bm25_retriever.add_records(
        doc_id="doc-time-empty",
        record_ids=["rec-1"],
        records=["database connection lost"],
        metadatas=[{"timestamp": 1000.0}],
    )

    res = bm25_retriever.search(
        "database", nb_results=5, start_time=2000.0, end_time=3000.0
    )
    assert res == []


def test_search_raises_when_start_time_after_end_time(
    bm25_retriever: BM25Retriever,
) -> None:
    with pytest.raises(RetrieverSearchError):
        bm25_retriever.search("timeout", start_time=3000.0, end_time=2000.0)


def test_search_raises_on_reserved_timestamp_key_in_metadata_filters(
    bm25_retriever: BM25Retriever,
) -> None:
    with pytest.raises(RetrieverSearchError):
        bm25_retriever.search("timeout", metadata_filters={"timestamp": 2000.0})

## Tests de BM25Retriever.get_incident_timeline()

def test_get_incident_timeline_returns_ordered_by_timestamp_asc(
    bm25_retriever: BM25Retriever,
) -> None:
    bm25_retriever.add_records(
        doc_id="doc-incident",
        record_ids=["rec-3", "rec-1", "rec-2"],
        records=[
            "service recovered",
            "db latency spike",
            "gateway timeout",
        ],
        metadatas=[
            {"timestamp": 3000.0},
            {"timestamp": 1000.0},
            {"timestamp": 2000.0},
        ],
    )

    res = bm25_retriever.get_incident_timeline()

    assert [r.record_id for r in res] == ["rec-1", "rec-2", "rec-3"]
    assert res[0].extract == "db latency spike"
    assert res[0].doc_id == "doc-incident"


def test_get_incident_timeline_excludes_records_without_timestamp(
    bm25_retriever: BM25Retriever,
) -> None:
    bm25_retriever.add_records(
        doc_id="doc-mixed",
        record_ids=["rec-no-ts", "rec-ts-2", "rec-ts-1"],
        records=[
            "unrelated record without timestamp",
            "second event",
            "first event",
        ],
        metadatas=[
            {"env": "prod"},
            {"timestamp": 2000.0, "env": "prod"},
            {"timestamp": 1000.0, "env": "prod"},
        ],
    )

    res = bm25_retriever.get_incident_timeline()

    assert [r.record_id for r in res] == ["rec-ts-1", "rec-ts-2"]


def test_get_incident_timeline_filters_by_time_range_and_metadata(
    bm25_retriever: BM25Retriever,
) -> None:
    bm25_retriever.add_records(
        doc_id="doc-incident",
        record_ids=["rec-1", "rec-2", "rec-3", "rec-4"],
        records=[
            "prod early",
            "staging mid",
            "prod mid error",
            "prod late",
        ],
        metadatas=[
            {"timestamp": 1000.0, "env": "prod", "level": "ERROR"},
            {"timestamp": 2000.0, "env": "staging", "level": "ERROR"},
            {"timestamp": 2000.0, "env": "prod", "level": "ERROR"},
            {"timestamp": 3000.0, "env": "prod", "level": "INFO"},
        ],
    )

    res = bm25_retriever.get_incident_timeline(
        metadata_filters={"env": "prod", "level": ["ERROR", "CRITICAL"]},
        start_time=1500.0,
        end_time=2500.0,
    )

    assert [r.record_id for r in res] == ["rec-3"]


def test_get_incident_timeline_no_match_returns_empty(
    bm25_retriever: BM25Retriever,
) -> None:
    bm25_retriever.add_records(
        doc_id="doc-incident",
        record_ids=["rec-1"],
        records=["error log"],
        metadatas=[{"timestamp": 1000.0, "env": "dev"}],
    )

    assert (
        bm25_retriever.get_incident_timeline(metadata_filters={"env": "prod"}) == []
    )
    assert (
        bm25_retriever.get_incident_timeline(start_time=2000.0, end_time=3000.0) == []
    )


def test_get_incident_timeline_raises_when_start_time_after_end_time(
    bm25_retriever: BM25Retriever,
) -> None:
    with pytest.raises(RetrieverSearchError):
        bm25_retriever.get_incident_timeline(start_time=3000.0, end_time=2000.0)


def test_get_incident_timeline_raises_on_reserved_timestamp_key(
    bm25_retriever: BM25Retriever,
) -> None:
    with pytest.raises(RetrieverSearchError):
        bm25_retriever.get_incident_timeline(metadata_filters={"timestamp": 2000.0})
