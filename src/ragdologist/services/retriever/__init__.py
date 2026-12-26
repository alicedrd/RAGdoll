from enum import StrEnum
from sqlalchemy.orm import Session, sessionmaker

from ragdologist.models.registry.fts_record import FTSTableName
from ragdologist.services.retriever.bm25_retriever import BM25Retriever
from ragdologist.services.retriever.rrf_retriever import RRFRetriever
from ragdologist.types import DocumentType

from .base_retriever import BaseRetriever
from .chromadb_retriever import ChromaDBRetriever

class RetrieverType(StrEnum):
    CHROMADB = "chromadb"
    BM25 = "bm25"
    HYBRID = "rrf"

def get_retriever(
    doc_type: DocumentType,
    retriever_type: RetrieverType,
    db_path: str,
    collection_name: str,
    sessionmaker: sessionmaker[Session] | None = None,
    fts_table_name: FTSTableName | None = None
) -> BaseRetriever:
    """Retriever factory."""
    
    if retriever_type == RetrieverType.CHROMADB:
        return ChromaDBRetriever(doc_type=doc_type, db_path=db_path, collection_name=collection_name)

    if retriever_type == RetrieverType.BM25:
        if sessionmaker is None:
            raise ValueError("sessionmaker is required for BM25Retriever")
        if fts_table_name is None:
            raise ValueError("fts table name is required for BM25Retriever")
        return BM25Retriever(doc_type=doc_type, sessionmaker=sessionmaker, table_name=fts_table_name)

    if retriever_type == RetrieverType.HYBRID:
        if sessionmaker is None:
            raise ValueError("session_maker is required for RRFRetriever, which uses BM25Retriever")
        if fts_table_name is None:
            raise ValueError("fts table name is required for BM25Retriever")
        bm25 = BM25Retriever(doc_type=doc_type, sessionmaker=sessionmaker, table_name=fts_table_name)
        chroma = ChromaDBRetriever(doc_type=doc_type, db_path=db_path, collection_name=collection_name)
        # SQLite is faster and more reliable for simple SELECTs by timestamp than Chroma
        return RRFRetriever([bm25, chroma], timeline_retriever=bm25)

    raise ValueError(f"Unknown retriever type: {retriever_type}")

__all__ = ["BaseRetriever", "RetrieverType", "get_retriever"]