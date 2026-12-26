
import logging
from typing import override

from ragdologist.models.api.search import SearchResElement
from ragdologist.services.retriever.base_retriever import BaseRetriever
from ragdologist.types import JsonValue

logger = logging.getLogger(__name__)

class RRFRetriever(BaseRetriever):
    """
    Retriever basé sur la fusion des rangs de différents retrievers (RRF):
    pour un résulat q, score(q) = somme des 1/(k + rang(q)) pour chaque retriever
    """
    
    def __init__(
        self, 
        retrievers: list[BaseRetriever], 
        k: int = 60, 
        fetch_k_factor: int = 5,
        timeline_retriever: BaseRetriever | None = None
    ):
        if not retrievers:
            raise ValueError("RRFRetriever needs at least one retriever to work")
        
        self._retrievers = retrievers
        self.k = k
        self.fetch_k_factor = fetch_k_factor
        self.timeline_retriever = timeline_retriever

    @override
    def add_records(
        self,
        doc_id: str,
        record_ids: list[str],
        records: list[str],
        metadatas: list[dict[str, JsonValue]] | None = None,
    ) -> None:
        for retriever in self._retrievers:
            retriever.add_records(doc_id, record_ids, records, metadatas=metadatas)

    @override
    def del_doc(self, doc_id: str):
        for retriever in self._retrievers:
            retriever.del_doc(doc_id)
    
    @override
    def get_incident_timeline(
        self, 
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None
    ) -> list[SearchResElement]:
        retr = self.timeline_retriever if self.timeline_retriever else self._retrievers[0]
        return retr.get_incident_timeline(metadata_filters, start_time, end_time)
        
    @override
    def search(
        self, 
        query: str, 
        nb_results: int = 3, 
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None
    ) -> list[SearchResElement]:
        """
        Implémentation de la RRF :
        score(q) = somme des 1/(k + rang(q)) pour chaque retriever
        """
        
        self._check_metadata_filters_integrity(metadata_filters)
        
        scores: dict[str, float] = {}
        elements: dict[str, SearchResElement] = {}
        # on a pas besoin de plus de résultats de chaque retriever
        # pour être surs de n'en rater aucun
        fetch_k = max(nb_results * self.fetch_k_factor, 30)
        
        for retriever in self._retrievers:
            results = retriever.search(
                query, 
                nb_results=fetch_k, 
                metadata_filters=metadata_filters,
                start_time=start_time,
                end_time=end_time
            )
            # dans la formule de la RRF, le rang le plus haut est 1
            for rank, result in enumerate(results, start = 1):
                scores[result.record_id] = scores.get(result.record_id, 0.0) + 1.0 / (self.k + rank)
                if not elements.get(result.record_id):
                    elements[result.record_id] = result
                    
        ranked_record_ids = sorted(
            scores,
            key=lambda record_id: scores[record_id],
            reverse=True
        )[:nb_results] # on ne garde que les nb_results plus hauts scores
        return [elements[rec_id] for rec_id in ranked_record_ids]