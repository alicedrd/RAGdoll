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
    def __init__(self, db_path: str, collection_name: str = 'docs'):
        self._client = chromadb.PersistentClient(path = db_path)
        self._collection = self._client.get_or_create_collection(collection_name)

    @override
    def add_records(self, docs: list[str], metadatas: list[dict[str, str | int | float | bool]] | None = None,) -> str:
        logger.info('Adding document to ChromaDB database')
        
        if metadatas is not None and len(metadatas) != len(docs):
            raise RetrieverIngestionError("extra_metadatas must have the same length as docs")
        
        doc_id = str(uuid.uuid4())
        chroma_metadatas = [
            cast(chromadb.Metadata, {
                **(metadatas[i] if metadatas else {}),
                "doc_id": doc_id,
            })
            for i in range(len(docs))
        ]

        self._collection.add(
            ids=[f"{doc_id}_{i}" for i in range(len(docs))],
            documents=docs,
            metadatas=chroma_metadatas,
        )
        return doc_id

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
        docs = results['documents']
        if docs is None:
            logger.warning('Nothing found in ChromaDB database !')
            return []
        else:
            return [SearchResElement(extract = d) for d in docs[0]]