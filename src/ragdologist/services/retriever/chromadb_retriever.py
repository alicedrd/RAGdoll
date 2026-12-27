## - Retriever class

import logging
import uuid
from collections.abc import Mapping
from typing import Any, cast, override

import chromadb

from ragdologist.core.exceptions import (
    DocNotFoundError,
    RetrieverIngestionError,
    RetrieverSearchError,
)
from ragdologist.models.api.search import SearchResElement
from ragdologist.services.retriever.base_retriever import BaseRetriever
from ragdologist.types import JSON_VALUE_TYPES, DocumentType, JsonValue

logger = logging.getLogger(__name__)

class ChromaDBRetriever(BaseRetriever):
    def __init__(self, doc_type: DocumentType, db_path: str, collection_name: str = 'records'):
        self.doc_type = doc_type
        self._client = chromadb.PersistentClient(path = db_path)
        self._collection = self._client.get_or_create_collection(collection_name)

    @override
    def add_records(
        self,
        doc_id: str,
        record_ids: list[str],
        records: list[str],
        metadatas: list[dict[str, JsonValue]] | None = None,
    ) -> None:
        logger.info(f'Adding {len(records)} records of doc_id {doc_id} to ChromaDB database')
        
        if len(record_ids) != len(records):
            raise RetrieverIngestionError("record ids must have the same length as records")
        if metadatas is not None and len(metadatas) != len(records):
            raise RetrieverIngestionError("extra_metadatas must have the same length as records")
        if not records:
            logger.warning(f"{doc_id} contains no records, skipping ingestion")
            return
    
        chroma_metadatas = [
            cast(chromadb.Metadata, {
                **(metadatas[i] if metadatas else {}),
                "doc_id": doc_id,
            })
            for i in range(len(records))
        ]

        self._collection.add(
            ids=record_ids,
            documents=records,
            metadatas=chroma_metadatas,
        )

    @override
    def del_doc(self, doc_id: str):
        logger.info(f'Deleting document {doc_id} from ChromaDB database')
        delete_result = self._collection.delete(where = {"doc_id": doc_id})
        if delete_result["deleted"] <= 0:
            raise DocNotFoundError(doc_id, "vector store")
        
        
    def _get_str_metadata_or_none(self, meta: Mapping[str, Any] | None, key: str) -> str | None:
        """
        Une métadonnée ChromaDB peut être une str, int, float, ou encore d'autres types
        comme SparseVector, etc.
        On est certains de ne récupérer pour remplir une SearchResElement que des métadonnées str,
        mais pour assurer la vérification de type, j'utilise cet helper.
        """
        val = meta.get(key) if meta else None
        return val if isinstance(val, str) else None
            
    def _get_str_metadata_or_raise(self, record_id: str, meta: Mapping[str, Any] | None, key: str) -> str:
        """Même helper en version stricte, pour les métadonnées obligatoires."""
        val = self._get_str_metadata_or_none(meta, key)
        if not val:
            raise RetrieverSearchError(f"metadata {key} in record {record_id} has type {type(val)} instead of str")
        return val
    
    def _extract_timestamp(self, meta: Mapping[str, object] | None) -> float | None:
        """Extracts timestamp from metadata."""
        if meta is None:
            return None
        ts = meta.get("timestamp")
        if isinstance(ts, (int, float)) and not isinstance(ts, bool):
            return float(ts)
        return None
    
    def _build_metadata_filter_clause(
        self, 
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None,
        start_time: float | None = None,
        end_time: float | None = None
    )-> dict[str, Any] | None:
        """
        Construit la clause de filtrage des métadonnées et filtrage temporel pour la requête ChromaDB faite dans search()
        """
        
        if start_time is not None and end_time is not None and start_time > end_time:
            raise RetrieverSearchError("start_time cannot be greater than end_time")
        
        conditions: list[dict[str, Any]] = []
            
        if metadata_filters:
            self._check_metadata_filters_integrity(metadata_filters)
            for key, value in metadata_filters.items():
                if isinstance(value, list):
                    conditions.append({key: {"$in": value}})
                elif isinstance(value, JSON_VALUE_TYPES):
                    conditions.append({key: value})
        
        if start_time is not None:
            conditions.append({"timestamp": {"$gte": start_time}})
        if end_time is not None:
            conditions.append({"timestamp": {"$lte": end_time}})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}
    
    @override
    def get_incident_timeline(
        self, 
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None
    ) -> list[SearchResElement]:
        metadata_filter_clause = self._build_metadata_filter_clause(metadata_filters, start_time, end_time)
        results = self._collection.get(
            include=["documents", "metadatas"],
            where=metadata_filter_clause
        )
        ids = results.get("ids") or []
        documents = results.get("documents") or []
        metadatas = results.get("metadatas") or []

        entries: list[tuple[float, SearchResElement]] = []
        for record_id, doc, meta in zip(ids, documents, metadatas):
            if meta is None:
                continue

            ts = meta.get("timestamp")
            # double check because bool inheritates from int
            if not isinstance(ts, (int, float)) or isinstance(ts, bool):
                continue

            doc_id = self._get_str_metadata_or_raise(record_id, meta, "doc_id")
            doc_name = meta.get("doc_name")
            entries.append(
                (
                    # timestamp will be used as key for sorting entries
                    float(ts),
                    SearchResElement(
                        record_id=record_id,
                        doc_id=doc_id,
                        doc_type=self.doc_type,
                        doc_name=doc_name if isinstance(doc_name, str) else None,
                        extract=doc,
                        timestamp=self._extract_timestamp(meta),
                        metadata={
                            k: v for k, v in meta.items() if isinstance(v, JSON_VALUE_TYPES)
                        },
                    ),
                )
            )

        entries.sort(key=lambda item: item[0])
        return [elem for _, elem in entries]

    @override
    def search(
        self, 
        query: str, 
        nb_results: int = 3, 
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None
    ) -> list[SearchResElement]:
        logger.info(f'Sending query to ChromaDB for {query}')
        
        metadata_filter_clause = self._build_metadata_filter_clause(metadata_filters, start_time, end_time)
        results = self._collection.query(
            query_texts=[query],
            n_results=nb_results,
            include=["documents", "metadatas"],
            where=metadata_filter_clause
        )
        records = results['documents']
        metadatas = results["metadatas"]
        ids = results["ids"]
        if not records or not records[0]:
            logger.warning('nothing found in ChromaDB database !')
            return []
        
        return [
            SearchResElement(
                extract=record,
                doc_id=self._get_str_metadata_or_raise(record_id, meta, "doc_id"),
                doc_type=self.doc_type,
                record_id=record_id,
                doc_name=self._get_str_metadata_or_none(meta, "doc_name"),
                timestamp=self._extract_timestamp(meta) if meta else None,
                metadata=(
                    {k: v for k, v in meta.items() if isinstance(v, JSON_VALUE_TYPES)}
                    if meta
                    else {}
                ),
            )
            for record, meta, record_id in zip(
                records[0],
                metadatas[0] if metadatas else [None] * len(records[0]),
                ids[0]
            )
        ]