from abc import ABC, abstractmethod
import re

from ragdoll.models.api.documents import AddDocsResponse
from ragdoll.models.api.search import SearchResElement
from ragdoll.types import JsonValue


class BaseRetriever(ABC):
    # utilisée pour valider chaque key des metadata filters 
    # éventuels passé à search()
    _VALID_METADATA_FILTER_KEY = re.compile(r"^[a-zA-Z0-9_]+$")

    @abstractmethod
    def add_records(
        self,
        doc_id: str,
        record_ids: list[str],
        records: list[str],
        metadatas: list[dict[str, JsonValue]] | None = None,
    ) -> None:
        pass

    @abstractmethod
    def del_doc(self, doc_id: str):
        pass

    @abstractmethod
    def search(self, query: str, nb_results: int = 3, metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None) -> list[SearchResElement]:
        pass