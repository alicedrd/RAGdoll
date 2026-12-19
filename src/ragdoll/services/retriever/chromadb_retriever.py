## - Retriever class

from typing import Any, cast, override

import chromadb
import logging
import uuid

from ragdoll.models.api.search import SearchResElement
from ragdoll.core.exceptions import DocNotFoundError, RetrieverIngestionError
from ragdoll.services.retriever.base_retriever import BaseRetriever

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
        metadatas: list[dict[str, str | int | float | bool]] | None = None,
    ) -> None:
        logger.info(f'Adding {len(records)} records of doc_id {doc_id} to ChromaDB database')
        
        if metadatas is not None and len(metadatas) != len(records):
            raise RetrieverIngestionError("extra_metadatas must have the same length as records")
        
        doc_id = str(uuid.uuid4())
        chroma_metadatas = [
            cast(chromadb.Metadata, {
                **(metadatas[i] if metadatas else {}),
                "doc_id": doc_id,
            })
            for i in range(len(records))
        ]

        self._collection.add(
            ids=[f"{doc_id}_{i}" for i in range(len(records))],
            documents=records,
            metadatas=chroma_metadatas,
        )

    @override
    def del_doc(self, doc_id: str):
        logger.info(f'Deleting document {doc_id} from ChromaDB database')
        delete_result = self._collection.delete(where = {"doc_id": doc_id})
        if delete_result["deleted"] <= 0:
            raise DocNotFoundError(doc_id, "vector store")

    @override
    def search(self, query: str, nb_results: int = 3) -> list[SearchResElement]:
        logger.info(f'Sending query to ChromaDB for {nb_results}')
        results = self._collection.query(query_texts = [query], n_results = nb_results)
        records = results['documents']
        if records is None:
            logger.warning('Nothing found in ChromaDB database !')
            return []
        else:
            return [SearchResElement(extract = d) for d in records[0]]