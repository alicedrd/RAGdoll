from pathlib import Path
import pytest

from ragdoll.core.exceptions import DocNotFoundError, RetrieverIngestionError, RetrieverSearchError
from ragdoll.services.retriever.chromadb_retriever import ChromaDBRetriever


@pytest.fixture
def chroma_retriever(tmp_path: Path) -> ChromaDBRetriever:
    """
    Fournit un ChromaDBRetriever utilisant un stockage Chroma dans un dossier temporaire.
    """
    
    return ChromaDBRetriever(
        db_path=str(tmp_path / "chroma_test"),
        collection_name="test_records",
    )


## Tests de ChromaDBRetriever.add_records()

def test_add_records_mismatched_record_ids_length(chroma_retriever: ChromaDBRetriever) -> None:
    with pytest.raises(RetrieverIngestionError):
        chroma_retriever.add_records(
            doc_id="doc-1",
            record_ids=["r1", "r2"],
            records=["seul texte"],
        )


def test_add_records_mismatched_metadatas_length(chroma_retriever: ChromaDBRetriever) -> None:
    with pytest.raises(RetrieverIngestionError):
        chroma_retriever.add_records(
            doc_id="doc-1",
            record_ids=["r1", "r2"],
            records=["texte 1", "texte 2"],
            metadatas=[{"doc_name": "a.log"}],
        )


def test_add_records_empty_list_skips_gracefully(chroma_retriever: ChromaDBRetriever) -> None:
    chroma_retriever.add_records(doc_id="doc-empty", record_ids=[], records=[])
    assert chroma_retriever.search("anything") == []


## Tests de ChromaDBRetriever.search()

def test_search_returns_extract_and_metadata(chroma_retriever: ChromaDBRetriever) -> None:
    chroma_retriever.add_records(
        doc_id="doc-1",
        record_ids=["r1", "r2"],
        records=[
            "database connection timeout on primary node",
            "user logged in successfully from web client",
        ],
        metadatas=[
            {"doc_name": "db.log"},
            {"doc_name": "auth.log"},
        ],
    )

    results = chroma_retriever.search("database timeout", nb_results=1)

    assert len(results) == 1
    assert results[0].doc_id == "doc-1"
    assert results[0].doc_name == "db.log"
    assert "timeout" in results[0].extract
    assert results[0].record_id == "r1"


def test_search_on_empty_collection_returns_empty(chroma_retriever: ChromaDBRetriever) -> None:
    assert chroma_retriever.search("timeout", nb_results=3) == []


def test_get_str_metadata_or_raise_valid(chroma_retriever: ChromaDBRetriever) -> None:
    assert (
        chroma_retriever._get_str_metadata_or_raise("aaa", {"doc_name": "app.log"}, "doc_name")
        == "app.log"
    )


@pytest.mark.parametrize(
    ("meta", "key"),
    [
        ({"count": 42}, "count"),
        ({"flag": True}, "flag"),
        (None, "doc_name"),
    ],
)
def test_get_str_metadata_or_raise_invalid(
    chroma_retriever: ChromaDBRetriever,
    meta: dict[str, object] | None,
    key: str,
) -> None:
    with pytest.raises(RetrieverSearchError):
        chroma_retriever._get_str_metadata_or_raise("aaa", meta, key)

## Tests de ChromaDBRetriever.del_doc()

def test_del_doc_removes_only_target_document(chroma_retriever: ChromaDBRetriever) -> None:
    chroma_retriever.add_records(
        doc_id="doc-1",
        record_ids=["r1"],
        records=["critical kernel panic on server alpha"],
    )
    chroma_retriever.add_records(
        doc_id="doc-2",
        record_ids=["r2"],
        records=["critical kernel panic on server beta"],
    )

    chroma_retriever.del_doc("doc-1")
    results = chroma_retriever.search("kernel panic", nb_results=5)

    assert len(results) == 1
    assert results[0].doc_id == "doc-2"


def test_del_doc_not_found_raises(chroma_retriever: ChromaDBRetriever) -> None:
    with pytest.raises(DocNotFoundError):
        chroma_retriever.del_doc("unknown-doc")

## Tests sur metadata filters

def test_search_filters_single_and_multiple_metadata_keys(
    chroma_retriever: ChromaDBRetriever,
) -> None:
    chroma_retriever.add_records(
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

    res_prod = chroma_retriever.search(
        "timeout",
        nb_results=10,
        metadata_filters={"env": "prod"},
    )
    assert {r.record_id for r in res_prod} == {"rec-prod-err", "rec-prod-info"}

    res_exact = chroma_retriever.search(
        "timeout",
        nb_results=10,
        metadata_filters={"env": "prod", "level": "ERROR"},
    )
    assert [r.record_id for r in res_exact] == ["rec-prod-err"]


def test_search_filters_supports_int_and_bool_values(
    chroma_retriever: ChromaDBRetriever,
) -> None:
    chroma_retriever.add_records(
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

    res = chroma_retriever.search(
        "request failed",
        nb_results=10,
        metadata_filters={"status": 500, "retryable": True},
    )
    assert [r.record_id for r in res] == ["rec-500-retry"]


def test_search_filters_with_list_values(chroma_retriever: ChromaDBRetriever) -> None:
    chroma_retriever.add_records(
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

    res = chroma_retriever.search(
        "timeout",
        nb_results=10,
        metadata_filters={"level": ["ERROR", "CRITICAL"]},
    )
    assert {r.record_id for r in res} == {"rec-err", "rec-crit"}


def test_search_filters_combines_list_and_scalar(
    chroma_retriever: ChromaDBRetriever,
) -> None:
    chroma_retriever.add_records(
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

    res = chroma_retriever.search(
        "timeout",
        nb_results=10,
        metadata_filters={"level": ["ERROR", "CRITICAL"], "env": "prod"},
    )
    assert [r.record_id for r in res] == ["rec-1"]


def test_search_filters_no_match_returns_empty(chroma_retriever: ChromaDBRetriever) -> None:
    chroma_retriever.add_records(
        doc_id="doc-1",
        record_ids=["rec-1"],
        records=["database connection lost"],
        metadatas=[{"env": "dev"}],
    )

    res = chroma_retriever.search("database", nb_results=5, metadata_filters={"env": "prod"})
    assert res == []


@pytest.mark.parametrize("bad_key", ["env.sub", "env-name", "a; DROP", ""])
def test_search_raises_on_invalid_metadata_filter_key(
    chroma_retriever: ChromaDBRetriever,
    bad_key: str,
) -> None:
    with pytest.raises(RetrieverSearchError):
        chroma_retriever.search("kernel", metadata_filters={bad_key: "prod"})


def test_search_raises_on_empty_metadata_filter_list(
    chroma_retriever: ChromaDBRetriever,
) -> None:
    with pytest.raises(RetrieverSearchError):
        chroma_retriever.search("kernel", metadata_filters={"env": []})


@pytest.mark.parametrize(
    "bad_value",
    [
        {"nested": "dict"},
        [{"nested": "dict"}],
        ["prod", None],
        None,
    ],
)
def test_search_raises_on_invalid_metadata_filter_value_type(
    chroma_retriever: ChromaDBRetriever,
    bad_value: object,
) -> None:
    with pytest.raises(RetrieverSearchError):
        chroma_retriever.search("kernel", metadata_filters={"env": bad_value})  # type: ignore[dict-item]