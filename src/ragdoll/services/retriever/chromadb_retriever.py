## - Retriever class

import logging
import uuid
from collections.abc import Mapping
from curses import meta
from typing import Any, cast, override

import chromadb

from ragdoll.core.exceptions import (
    DocNotFoundError,
    RetrieverIngestionError,
    RetrieverSearchError,
)
from ragdoll.models.api.search import SearchResElement
from ragdoll.services.retriever.base_retriever import BaseRetriever
from ragdoll.types import JSON_VALUE_TYPES, JsonValue

logger = logging.getLogger(__name__)

class ChromaDBRetriever(BaseRetriever):
    def __init__(self, db_path: str, collection_name: str = 'records'):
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
    
    def _build_metadata_filter_clause(self, metadata_filters: dict[str, JsonValue | list[JsonValue]] | None) -> dict[str, Any] | None:
        """
        Construit la clause de filtrage des métadonnées pour la requête ChromaDB faite dans search()
        """
        
        if not metadata_filters:
            return None

        conditions: list[dict[str, Any]] = []
        for key, value in metadata_filters.items():
            if not self._VALID_METADATA_FILTER_KEY.match(key):
                raise RetrieverSearchError(f"invalid metadata filter key : {key!r}")

            if isinstance(value, list):
                if not value:
                    raise RetrieverSearchError(f"empty metadata filter list for key : {key!r}")
                if not all(isinstance(v, JSON_VALUE_TYPES) for v in value):
                    raise RetrieverSearchError(f"invalid metadata filter list item type for key : {key!r}")
                conditions.append({key: {"$in": value}})
            elif isinstance(value, JSON_VALUE_TYPES):
                conditions.append({key: value})
            else:
                raise RetrieverSearchError(f"invalid metadata filter value type : {type(value).__name__}")

        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    @override
    def search(self, query: str, nb_results: int = 3, metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None) -> list[SearchResElement]:
        logger.info(f'Sending query to ChromaDB for {nb_results}')
        
        metadata_filter_clause = self._build_metadata_filter_clause(metadata_filters)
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
            logger.warning('Nothing found in ChromaDB database !')
            return []
        
        return [
            SearchResElement(
                extract=record,
                doc_id=self._get_str_metadata_or_raise(record_id, meta, "doc_id"),
                record_id=record_id,
                doc_name=self._get_str_metadata_or_none(meta, "doc_name")
            )
            for record, meta, record_id in zip(
                records[0],
                metadatas[0] if metadatas else [None] * len(records[0]),
                ids[0]
            )
        ]