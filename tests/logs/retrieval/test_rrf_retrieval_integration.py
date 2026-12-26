from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from ragdologist.core.exceptions import DocNotFoundError
from ragdologist.models.registry.fts_record import FTSTableName
from ragdologist.services.retriever.bm25_retriever import BM25Retriever
from ragdologist.services.retriever.chromadb_retriever import ChromaDBRetriever
from ragdologist.services.retriever.rrf_retriever import RRFRetriever


@pytest.fixture
def rrf_integration_retriever(tmp_path: Path) -> RRFRetriever:
    engine = create_engine("sqlite:///:memory:")
    SessionLocal = sessionmaker(bind=engine, class_=Session)

    bm25 = BM25Retriever(sessionmaker=SessionLocal, table_name=FTSTableName.LOGS)
    chroma = ChromaDBRetriever(
        db_path=str(tmp_path / "chroma_integration"),
        collection_name="integration_records",
    )
    return RRFRetriever(retrievers=[bm25, chroma], k=60)


@pytest.mark.integration
def test_rrf_ingestion_search_and_deduplication(rrf_integration_retriever: RRFRetriever) -> None:
    rrf_integration_retriever.add_records(
        doc_id="doc-logs-1",
        record_ids=["r1", "r2", "r3"],
        records=[
            "ERROR svc-auth.prod connection timeout to primary database",
            "WARNING cache eviction triggered due to memory pressure",
            "INFO user authentication completed successfully",
        ],
        metadatas=[
            {"doc_name": "auth.log"},
            {"doc_name": "cache.log"},
            {"doc_name": "auth.log"},
        ],
    )

    results = rrf_integration_retriever.search("svc-auth.prod database timeout", nb_results=3)

    assert len(results) >= 1
    assert results[0].record_id == "r1"
    assert results[0].doc_id == "doc-logs-1"
    record_ids = [r.record_id for r in results]
    assert len(record_ids) == len(set(record_ids))


@pytest.mark.integration
def test_rrf_complementary_lexical_and_semantic_hits(rrf_integration_retriever: RRFRetriever) -> None:
    rrf_integration_retriever.add_records(
        doc_id="doc-logs-2",
        record_ids=["rec-exact", "rec-semantic", "rec-noise"],
        records=[
            "fatal kernel crash on node_eu-west.42",
            "system ran out of disk space and stopped accepting writes",
            "INFO user logged in successfully"
        ],
    )

    exact_res = rrf_integration_retriever.search("node_eu-west.42", nb_results=2)
    assert exact_res[0].record_id == "rec-exact"

    semantic_res = rrf_integration_retriever.search("storage full cannot save files", nb_results=2)
    assert semantic_res[0].record_id == "rec-semantic"


@pytest.mark.integration
def test_rrf_del_doc_removes_from_both_stores(rrf_integration_retriever: RRFRetriever) -> None:
    rrf_integration_retriever.add_records(
        doc_id="doc-a",
        record_ids=["ra1"],
        records=["critical timeout error on svc-billing.prod"],
    )
    rrf_integration_retriever.add_records(
        doc_id="doc-b",
        record_ids=["rb1"],
        records=["critical timeout error on svc-orders.prod"],
    )

    rrf_integration_retriever.del_doc("doc-a")

    results = rrf_integration_retriever.search("critical timeout error", nb_results=5)
    assert [r.doc_id for r in results] == ["doc-b"]
    assert [r.record_id for r in results] == ["rb1"]
    
    with pytest.raises(DocNotFoundError):
        rrf_integration_retriever.del_doc("doc-a")
        
@pytest.mark.integration
def test_rrf_filters_by_metadata_and_time_range(rrf_integration_retriever: RRFRetriever) -> None:
    rrf_integration_retriever.add_records(
        doc_id="doc-logs-filter",
        record_ids=["rec-old-prod", "rec-mid-staging", "rec-mid-prod", "rec-new-prod"],
        records=[
            "ERROR timeout on payment gateway",
            "ERROR timeout on payment gateway",
            "ERROR timeout on payment gateway",
            "ERROR timeout on payment gateway",
        ],
        metadatas=[
            {"timestamp": 1000.0, "env": "prod"},
            {"timestamp": 2000.0, "env": "staging"},
            {"timestamp": 2000.0, "env": "prod"},
            {"timestamp": 3000.0, "env": "prod"},
        ],
    )

    results = rrf_integration_retriever.search(
        "timeout payment gateway",
        nb_results=5,
        metadata_filters={"env": "prod"},
        start_time=1500.0,
        end_time=2500.0,
    )

    assert [r.record_id for r in results] == ["rec-mid-prod"]

@pytest.mark.integration
@pytest.mark.parametrize("reverse_order", [False, True])
def test_rrf_get_incident_timeline_end_to_end(
    tmp_path: Path,
    reverse_order: bool,
) -> None:
    engine = create_engine("sqlite:///:memory:")
    SessionLocal = sessionmaker(bind=engine, class_=Session)

    bm25 = BM25Retriever(sessionmaker=SessionLocal, table_name=FTSTableName.LOGS)
    chroma = ChromaDBRetriever(
        db_path=str(tmp_path / f"chroma_timeline_{reverse_order}"),
        collection_name="timeline_records",
    )
    retrievers = [chroma, bm25] if reverse_order else [bm25, chroma]
    rrf = RRFRetriever(retrievers=retrievers, k=60, timeline_retriever=bm25)

    rrf.add_records(
        doc_id="doc-incident",
        record_ids=["rec-late", "rec-no-ts", "rec-early", "rec-staging", "rec-mid"],
        records=[
            "INFO service recovered",
            "INFO unrelated log without timestamp",
            "ERROR db latency spike",
            "ERROR staging timeout",
            "ERROR gateway timeout",
        ],
        metadatas=[
            {"timestamp": 3000.0, "env": "prod", "doc_name": "incident.log"},
            {"env": "prod", "doc_name": "incident.log"},
            {"timestamp": 1000.0, "env": "prod", "doc_name": "incident.log"},
            {"timestamp": 2000.0, "env": "staging", "doc_name": "incident.log"},
            {"timestamp": 2000.0, "env": "prod", "doc_name": "incident.log"},
        ],
    )

    timeline = rrf.get_incident_timeline(
        metadata_filters={"env": "prod"},
        start_time=1000.0,
        end_time=3000.0,
    )

    assert [r.record_id for r in timeline] == ["rec-early", "rec-mid", "rec-late"]

