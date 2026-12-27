from abc import ABC, abstractmethod
from datetime import datetime
import json
import logging
import re
from typing import Any, cast, override

from sqlalchemy import CursorResult, Select, delete, func, insert, select, text
from sqlalchemy.orm import Session, sessionmaker

from ragdologist.core.exceptions import DocNotFoundError, RetrieverIngestionError, RetrieverSearchError
from ragdologist.models.api.documents import AddDocsResponse
from ragdologist.models.api.search import SearchResElement
from ragdologist.models.registry.fts_record import create_records_fts_table, FTSTableName
from ragdologist.services.retriever.base_retriever import BaseRetriever
from ragdologist.types import DocumentType, JSON_VALUE_TYPES, JsonValue, JSON_VALUE_TYPES

logger = logging.getLogger(__name__)

class BM25Retriever(BaseRetriever):
    """
    Retriever basé sur la recherche lexicale BM25.
    
    Utilise une table virtuelle SQLite FTS5
    pour le stockage de textes et la recherche par rang.
    On tokenize le texte en conservant les ., _ et - internes, indispensables pour
    la recherche lexicale dans les logs.
    """
    
    def __init__(self, doc_type: DocumentType, sessionmaker: sessionmaker[Session], table_name: FTSTableName):
        self.doc_type = doc_type
        self._sessionmaker = sessionmaker
        with self._sessionmaker() as session:
            self._fts_table = create_records_fts_table(session, table_name=table_name)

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
        metadatas: list[dict[str, JsonValue]] | None = None,
    ) -> None:
        if len(record_ids) != len(records):
            raise RetrieverIngestionError("record ids must have the same length as records")
        if not records:
            logger.warning(f"{doc_id} contains no records, skipping ingestion")
            return
        if metadatas is not None and len(metadatas) != len(records): 
            raise RetrieverIngestionError("metadatas length must match records number")
        
        metadata_list = metadatas if metadatas else [{}] * len(records)
        rows = [{
            self._fts_table.c.record_id.name: record_id,
            self._fts_table.c.doc_id.name: doc_id,
            self._fts_table.c.raw_text.name: record,
            self._fts_table.c.tokenized_text.name: self.tokenize(record),
            self._fts_table.c.metadata_json.name: json.dumps(meta) if meta else "{}" 
        } for record_id, record, meta in zip(record_ids, records, metadata_list)]
        with self._sessionmaker() as session:
            session.execute(insert(self._fts_table), rows)
            session.commit()

    @override
    def del_doc(self, doc_id: str):
        with self._sessionmaker() as session:
            statement = delete(self._fts_table).where(self._fts_table.c.doc_id == doc_id)
            result = cast(CursorResult[Any], session.execute(statement))
            session.commit()
        if result.rowcount == 0:
            raise DocNotFoundError(doc_id, store="BM25 SQL table")
    
    def _apply_filters[*Ts](
        self,
        stmt: Select[*Ts],
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> Select[*Ts]:
        """
        Applies metadata and temporal filters to a SQLAlchemy request on the logs/docs FTS table.
        """
        
        if start_time is not None and end_time is not None and start_time > end_time:
            raise RetrieverSearchError("start_time cannot be greater than end_time")

        if metadata_filters:
            self._check_metadata_filters_integrity(metadata_filters)
            for key, value in metadata_filters.items():
                field = func.json_extract(self._fts_table.c.metadata_json, f"$.{key}")
                # cas d'un filtre {"level": ["ERROR", "WARN"]}
                if isinstance(value, list):
                    stmt = stmt.where(field.in_(value))
                # cas d'un filtre {"level": "ERROR"}
                else:
                    stmt = stmt.where(field == value)

        timestamp_col = func.json_extract(
            self._fts_table.c.metadata_json, "$.timestamp"
        )
        if start_time is not None:
            stmt = stmt.where(timestamp_col >= start_time)
        if end_time is not None:
            stmt = stmt.where(timestamp_col <= end_time)

        return stmt
    
    
    def get_incident_timeline(
        self,
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> list[SearchResElement]:
        """
        Returns all records matching metadata and temporal filters,
        ordered by ascending timestamp.
        """
        
        timestamp_col = func.json_extract(
            self._fts_table.c.metadata_json, "$.timestamp"
        )
        stmt = select(
            self._fts_table.c.doc_id,
            self._fts_table.c.record_id,
            self._fts_table.c.raw_text,
            self._fts_table.c.metadata_json,
            timestamp_col.label("timestamp"),
        ).where(timestamp_col.is_not(None))
        stmt = self._apply_filters(stmt, metadata_filters, start_time, end_time)
        stmt = stmt.order_by(timestamp_col.asc())

        with self._sessionmaker() as session:
            rows = session.execute(stmt).mappings().all()

        return [
            SearchResElement(
                extract=row["raw_text"],
                doc_id=row["doc_id"],
                doc_type=self.doc_type,
                record_id=row["record_id"],
                timestamp=row["timestamp"],
                metadata=self._parse_metadata(row["metadata_json"]),
            )
            for row in rows
        ]

    @staticmethod
    def _parse_metadata(raw_json: str | None) -> dict[str, JsonValue]:
        if not raw_json:
            return {}
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            return {}
        if not isinstance(parsed, dict):
            return {}
        return {k: v for k, v in parsed.items() if isinstance(v, JSON_VALUE_TYPES)}
        
        
    def _build_fts_query(self, query: str) -> str:
        """
        FTS5 interprète les signes qu'on inclut dans les tokens comme des opérateurs
        (- est l'op. NOT pour lui, et . lève une OperationalError).
        Pour rechercher littéralement le token a.a.a.a par exemple,
        il faut l'encadrer de "", ce qui donne "a.a.a.a".
        """
        
        tokens = self.tokenize(query).split()
        if not tokens:
            return ""
        # on entoure chaque token de guillemets doubles
        tokens = [f'"{token}"' for token in tokens]
        return " OR ".join(tokens)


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
        Utilise la table FTS5 pour récupérer les nb_results résultats
        dont le score BM25 par rapport à query est le plus haut.
        Applique les éventuels metadata filters passés.
        """
        
        fts_query = self._build_fts_query(query)
        if not fts_query:
            return []
        
        if start_time is not None and end_time is not None and start_time > end_time:
            raise RetrieverSearchError("start_time cannot be greater than end_time")
        
        table_name = self._fts_table.name
        with self._sessionmaker() as session:
            score = func.bm25(text(table_name)).label("score")
            timestamp_col = func.json_extract(self._fts_table.c.metadata_json, "$.timestamp")
            stmt = (
                select(
                    self._fts_table.c.doc_id,
                    self._fts_table.c.record_id,
                    self._fts_table.c.raw_text,
                    self._fts_table.c.metadata_json,
                    timestamp_col.label("timestamp"),
                    score,
                )
                # MATCH est réservé aux tables FTS
                # c'est l'équivalent de LIKE, mais qui utilise l'indexation
                .where(text(f"{table_name} MATCH :query"))
            )
            stmt = self._apply_filters(stmt, metadata_filters, start_time, end_time)
            # le score BM25 SQLite est négatif et inversé
            # (plus petit = plus proche de la query)
            stmt = stmt.order_by(score.asc()).limit(nb_results)
            rows = session.execute(stmt, {"query": fts_query}).mappings().all()

        return [
            SearchResElement(
                extract=row["raw_text"],
                doc_id=row["doc_id"],
                doc_type=self.doc_type,
                record_id=row["record_id"],
                timestamp=row["timestamp"],
                metadata=self._parse_metadata(row["metadata_json"]),
            )
            for row in rows
        ]

                    
