# -- RAG engine main service class

import io
import logging
from collections.abc import Sequence
from unittest.mock import Base
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import NoResultFound
from sqlalchemy.orm import Session

from ragdoll.core.exceptions import (
    DocNotFoundError,
    EmptyFileParsingError,
    NoSearchResult,
    RagEngineInternalError,
    RetrieverIngestionError,
    WrongEncodingError,
)
from ragdoll.models.api.chat import ChatResponse
from ragdoll.models.api.documents import AddDocsResponse
from ragdoll.models.api.logs import AddLogsResponse
from ragdoll.models.api.search import SearchResElement
from ragdoll.models.registry.doc_record import DocRecord
from ragdoll.models.registry.query_record import QueryRecord
from ragdoll.services.generator_llm.base_generator import BaseGenerator
from ragdoll.services.parser.logs.log_parser import parse_log_file
from ragdoll.services.parser.logs.log_serializer import (
    serialize_log_metadata,
    serialize_log_to_embedding_text,
)
from ragdoll.services.parser.pdf.pdf_chunker import chunk_text
from ragdoll.services.parser.pdf.pdf_parser import parse_doc
from ragdoll.services.retriever.base_retriever import BaseRetriever
from ragdoll.types import DocumentType, JsonValue
from ragdoll.utils import clean_name

logger = logging.getLogger(__name__)

class RagEngine:
    def __init__(
        self, 
        log_retriever: BaseRetriever, 
        docs_retriever: BaseRetriever,
        generator: BaseGenerator
    ):
        self._log_retriever = log_retriever
        self._docs_retriever = docs_retriever
        self._generator = generator
        
    def _get_retriever_from_type(self, type: DocumentType) -> BaseRetriever:
        if type == DocumentType.LOGS:
            return self._log_retriever
        elif type == DocumentType.DOCS:
            return self._docs_retriever
        else:
            raise RagEngineInternalError(f"unknown records type {type}")
        
    def _index_records(
        self,
        session: Session | None,
        doc_name: str,
        size_in_bytes: int,
        content_type: str,
        records: list[str],
        metadatas: list[dict[str, JsonValue]],
        records_type: DocumentType, # "logs" ou "docs"
    ) -> str:
        doc_id = str(uuid4())
        record_ids = [f"{doc_id}_{i}" for i in range(len(records))]
        
        retr = self._get_retriever_from_type(records_type)
        retr.add_records(
            doc_id=doc_id,
            record_ids=record_ids,
            records=records,
            metadatas=metadatas,
        )
        
        if session is not None:
            doc_record = DocRecord(
                id = doc_id,
                doc_name = doc_name,
                chunk_count = len(records),
                size_in_bytes = size_in_bytes,
                content_type = content_type
            )
            try:
                session.add(doc_record)
                logger.info(f"Document record of {doc_id} added to DB")
                session.commit()
            except Exception:
                logger.error(f"SQL error during insertion of doc {doc_id} to DB, reverting vectorstore insertions")
                retr.del_doc(doc_id)
                raise
        
        return doc_id
    
        
    # ingest new logs
    def ingest_logs(self, session: Session | None, content: bytes, filename: str) -> AddLogsResponse:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as e:
            raise WrongEncodingError(filename=filename) from e
        
        parsing_result = parse_log_file(text)
        if (parsing_result.nb_accepted == parsing_result.nb_rejected == 0):
            raise EmptyFileParsingError(filename=filename)
        
        if parsing_result.nb_accepted == 0:
            return AddLogsResponse(
                accepted=0,
                rejected=parsing_result.nb_rejected,
                errors=parsing_result.errors
            )

        texts = [serialize_log_to_embedding_text(event) for event in parsing_result.accepted_events]
        metadatas = [serialize_log_metadata(event) for event in parsing_result.accepted_events]
        doc_id = self._index_records(
            session, 
            filename, 
            len(content), 
            "application/json", 
            texts, 
            metadatas, 
            records_type=DocumentType.LOGS
        )
        
        return AddLogsResponse(
            doc_id=doc_id,
            accepted=parsing_result.nb_accepted,
            rejected=parsing_result.nb_rejected,
            errors=parsing_result.errors
        )

    # ingest a new document
    def ingest_doc(self, session: Session | None, content: bytes, doc_name: str, filename: str, mime: str) -> AddDocsResponse:
        if not doc_name.strip():
            logger.debug(f"No doc name specified, using filename {filename}")
            doc_name = filename
        doc_name = clean_name(doc_name)

        text = parse_doc(io.BytesIO(content), filename, mime)
        if not text.strip():
            raise EmptyFileParsingError(filename)
        
        chunks = chunk_text(text)
        metadatas: list[dict[str, JsonValue]] = [{
            "filename": doc_name,
            "chunk_index": str(i)
        } for i in range(len(chunks))]
        doc_id = self._index_records(
            session, 
            doc_name, 
            len(content), 
            mime, 
            chunks, 
            metadatas, 
            records_type=DocumentType.DOCS
        )

        return AddDocsResponse(id = doc_id, doc_name = doc_name, chunk_count = len(chunks))

    # forget a document if it is stored
    def forget_doc(self, session: Session, doc_id: str):
        try:
            doc = session.get_one(DocRecord, doc_id)
        except NoResultFound as e:
            raise DocNotFoundError(doc_id, "SQL DB") from e
        # no point in catching other exceptions,
        # since exceptions that should trigger a 500 are already handled 
        # in exceptions.py:handle_sql_exception

        retr = self._get_retriever_from_type(doc.doc_type)
        retr.del_doc(doc_id)
        # if the doc can't be deleted by the retriever,
        # the following code won't ever be executed

        session.delete(doc)
        session.commit()
        # again, no point in catching here

    # retrieve list of stored documents
    def get_documents_list(self, session: Session) -> Sequence[DocRecord]:
        stmt = select(DocRecord).order_by(DocRecord.created_at.desc())
        docs = session.scalars(stmt).all()
        return docs

    # get info about a single document
    def get_document_info(self, session: Session, doc_id: str) -> DocRecord:
        try:
            doc = session.get_one(DocRecord, doc_id)
        except NoResultFound as e:
            raise DocNotFoundError(doc_id, "SQL DB") from e

        return doc
    
    # incident timeline
    def get_incident_timeline(
        self,
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None
    ) -> list[SearchResElement]:
        retr = self._get_retriever_from_type(DocumentType.LOGS)
        return retr.get_incident_timeline(metadata_filters, start_time, end_time)

    # search extracts
    def search(self, query: str, top_k: int, type: DocumentType) -> list[SearchResElement]:
        retr = self._get_retriever_from_type(type)
        context = retr.search(query, nb_results = top_k)
        if len(context) == 0:
            raise NoSearchResult(query)
        return context

    # ask a question to the RAG
    def ask_question(self, question: str, top_k: int, session: Session | None, about_what: DocumentType) -> ChatResponse:
        retr = self._get_retriever_from_type(about_what)
        context = [c.extract for c in retr.search(question, nb_results = top_k)]
        answer = self._generator.ask(question, context)
        # trace the request by adding it to the DB
        # mandatory for evaluating our RAG later
        # (we'll use traced requests and pass them to Ragas)
        if session is not None:
            doc_record = QueryRecord(
                model = self._generator.get_model_name(),
                question = question,
                contexts = context,
                answer = answer
            )
            try:
                session.add(doc_record)
                logger.info("Query record added to DB")
                session.commit()
            except Exception:
                logger.error("SQL error during insertion of query record to DB")
                raise
        return ChatResponse(answer = answer, sources = context)