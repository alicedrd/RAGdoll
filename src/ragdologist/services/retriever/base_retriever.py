import re
from abc import ABC, abstractmethod
from datetime import datetime

from ragdologist.core.exceptions import RetrieverSearchError
from ragdologist.models.api.documents import AddDocsResponse
from ragdologist.models.api.search import SearchResElement
from ragdologist.types import JSON_VALUE_TYPES, JsonValue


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
    
    def _check_metadata_filters_integrity(self, metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None) -> None:
        if metadata_filters:
            for key, value in metadata_filters.items():
                if not self._VALID_METADATA_FILTER_KEY.match(key):
                    raise RetrieverSearchError(f"invalid metadata filter key : {key!r}")
                if key in ("timestamp", "timestamp_iso"):
                    raise RetrieverSearchError(f"{key} cannot be used for exact metadata filtering, use start_time and end_time instead")
                # cas d'un filtre {"level": ["ERROR", "WARN"]}
                if isinstance(value, list):
                    if not value:
                        raise RetrieverSearchError(f"empty metadata filter list for key : {key!r}")
                    if not all(isinstance(v, JSON_VALUE_TYPES) for v in value):
                        raise RetrieverSearchError(f"invalid metadata filter value type : {type(value)!s}")
                # cas d'un filtre {"level": "ERROR"}
                else:
                    if not isinstance(value, JSON_VALUE_TYPES):
                        raise RetrieverSearchError(f"invalid metadata filter value type : {type(value)!s}")
                    
    @abstractmethod
    def get_incident_timeline(
        self,
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None
    ) -> list[SearchResElement]:
        pass
    
    @abstractmethod
    def search(
        self, 
        query: str, 
        nb_results: int = 3, 
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None
    ) -> list[SearchResElement]:
        pass