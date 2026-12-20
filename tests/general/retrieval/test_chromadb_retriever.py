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
