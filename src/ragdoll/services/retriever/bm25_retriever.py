from abc import ABC, abstractmethod
import re
from typing import override

from ragdoll.models.api.documents import AddDocsResponse
from ragdoll.models.api.search import SearchResElement
from ragdoll.services.retriever.base_retriever import BaseRetriever

class BM25Retriever(BaseRetriever):
    def __init__(self):
        pass

    @staticmethod
    def tokenize(text: str) -> str:
        """
        Transforme un texte en une chaîne exploitable pour l'indexation BM25.
        On utilise le pattern suivant :
        - Mise en minuscules
        - On extrait les tokens de base (tokens alphanumériques, avec ponctuation pour logs)
        - On retire les ., _ et - au début et à la fin des tokens
        - On élimine les tokens devenus vides
        """
        
        text = text.lower()
        tokens = re.findall(r"[a-z0-9._-]+", text)
        tokens = [token.strip("._-") for token in tokens]
        tokens = [token for token in tokens if token]
        return " ".join(tokens)
    
    @override
    def add_records(
        self,
        doc_id: str,
        record_ids: list[str],
        records: list[str],
        metadatas: list[dict[str, str | int | float | bool]] | None = None,
    ) -> None:
        pass

    @override
    def del_doc(self, doc_id: str):
        pass

    @override
    def search(self, query: str, nb_results: int = 3) -> list[SearchResElement]:
        pass
