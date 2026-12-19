from abc import ABC, abstractmethod

from ragdoll.models.api.documents import AddDocsResponse
from ragdoll.models.api.search import SearchResElement

class BaseRetriever(ABC):
    @abstractmethod
    def add_records(self, docs: list[str], metadatas: list[dict] | None = None) -> str:
        pass

    @abstractmethod
    def del_doc(self, doc_id: str):
        pass

    @abstractmethod
    def search(self, query: str, nb_results: int = 3) -> list[SearchResElement]:
        pass

    def __query_failure(self):
        raise Exception("Cannot retrieve answer from collection")