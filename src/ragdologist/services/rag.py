# -- RAG engine main service class

import io
import logging
from re import S
import time
import token
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from unittest.mock import Base
from uuid import uuid4

import durationpy
from sqlalchemy import select
from sqlalchemy.exc import NoResultFound
from sqlalchemy.orm import Session

from ragdologist.core.exceptions import (
    DocNotFoundError,
    EmptyFileParsingError,
    RagEngineInternalError,
    RetrieverIngestionError,
    WrongEncodingError,
)
from ragdologist.models.api.chat import ChatResponse
from ragdologist.models.api.diagnosis import (
    DiagnosisConfidence,
    IncidentDiagnosis,
    RawLLMIncidentDiagnosis,
)
from ragdologist.models.api.documents import AddDocsResponse
from ragdologist.models.api.logs import AddLogsResponse
from ragdologist.models.api.search import SearchResElement
from ragdologist.models.registry.doc_record import DocRecord
from ragdologist.models.registry.query_record import QueryRecord, QueryType
from ragdologist.services.agent.agent_loop import AgentLoop
from ragdologist.services.agent.agent_tracer import AgentTracer
from ragdologist.services.agent.tool_catalog.tool_incident_timeline import IncidentTimelineTool
from ragdologist.services.agent.tool_catalog.tool_search_docs import SearchDocsTool
from ragdologist.services.agent.tool_catalog.tool_search_logs import SearchLogsTool
from ragdologist.services.agent.tool_registry import ToolRegistry
from ragdologist.services.agent.tool_runner import ToolRunner
from ragdologist.services.context_builder import ContextBuilder
from ragdologist.services.generator_llm.base_generator import BaseGenerator
from ragdologist.services.parser.logs.log_parser import parse_log_file
from ragdologist.services.parser.logs.log_serializer import (
    serialize_log_metadata,
    serialize_log_to_embedding_text,
)
from ragdologist.services.parser.pdf.pdf_chunker import chunk_text
from ragdologist.services.parser.pdf.pdf_parser import parse_doc
from ragdologist.services.retriever.base_retriever import BaseRetriever
from ragdologist.types import DocumentType, JsonValue
from ragdologist.utils import clean_name

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class DiagnosisPipelineOutput:
    """
    We need the full pipeline output,
    including contexts retrieved and those really sent,
    for evaluating.
    """
    
    diagnosis: IncidentDiagnosis
    used_results: list[SearchResElement]
    retrieved_results: list[SearchResElement]
    agent_trace: list[dict[str, Any]] | None = None

class RagEngine:
    def __init__(
        self, 
        log_retriever: BaseRetriever, 
        docs_retriever: BaseRetriever,
        generator: BaseGenerator,
        context_token_limit: int,
        agent_enabled: bool,
        max_agent_loop_iterations: int
    ):
        self._log_retriever = log_retriever
        self._docs_retriever = docs_retriever
        self._generator = generator
        self._context_builder = ContextBuilder(
            token_limit=context_token_limit,
            generator=generator
        )
        self.agent_enabled = agent_enabled
        
        if self.agent_enabled:
            self.max_agent_loop_iterations = max_agent_loop_iterations
            self._tool_registry = ToolRegistry()
            self._register_tools()
            self._tool_runner = ToolRunner(registry=self._tool_registry)
            
    def _register_tools(self) -> None:
        self._tool_registry.register(SearchDocsTool(self._docs_retriever))
        self._tool_registry.register(SearchLogsTool(self._log_retriever))
        self._tool_registry.register(IncidentTimelineTool(self._log_retriever))
        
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
                content_type = content_type,
                doc_type = records_type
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
    def search(
        self, 
        query: str, 
        top_k: int, 
        type: DocumentType,
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None
    ) -> list[SearchResElement]:
        retr = self._get_retriever_from_type(type)
        context = retr.search(
            query,
            nb_results=top_k,
            metadata_filters=metadata_filters,
            start_time=start_time,
            end_time=end_time 
        )
        return context
    
    def _resolve_evidence_ids(
        self,
        raw_indexes: list[int],
        used_results: list[SearchResElement],
    ) -> list[str]:
        resolved: list[str] = []
        seen_record_ids: set[str] = set()

        for raw_id in raw_indexes:
            if not (1 <= raw_id <= len(used_results)):
                raise RagEngineInternalError(
                    f"evidence index{raw_id} is out of range (only {len(used_results)} extracts provided)"
                )

            record_id = used_results[raw_id - 1].extract
            if record_id not in seen_record_ids:
                seen_record_ids.add(record_id)
                resolved.append(record_id)

        return resolved

    # runs the diagnosis pipeline
    def generate_diagnosis(
        self,
        question: str,
        top_k: int,
        session: Session | None,
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None
    ) -> DiagnosisPipelineOutput:
        evidence_logs: list[SearchResElement] = []
        evidence_docs: list[SearchResElement] = []
        tracer = AgentTracer()
        
        try:
            if self.agent_enabled:
                if metadata_filters or start_time or end_time:
                    logger.warning("filters applied to generate_diagnosis even though agent mode is enabled : ignoring them")
                
                loop = AgentLoop(
                    generator=self._generator,
                    tracer=tracer,
                    tool_registry=self._tool_registry,
                    tool_runner=self._tool_runner,
                    max_loop_iterations=self.max_agent_loop_iterations
                )
                final_state = loop.run(question)
                evidence_logs = final_state.evidence_logs
                evidence_docs = final_state.evidence_docs
            else:
                evidence_logs = self._log_retriever.search(
                    question, 
                    nb_results=top_k,
                    metadata_filters=metadata_filters,
                    start_time=start_time,
                    end_time=end_time 
                )
            
            context = self._context_builder.build(question, evidence_logs=evidence_logs, evidence_docs=evidence_docs)
            t0 = time.perf_counter()
            raw_diagnosis = self._generator.generate_diagnosis(context)
            llm_call_duration = time.perf_counter() - t0
            if tracer:
                tracer.record(
                    "llm_called", 
                    model=self._generator.get_model_name(),
                    tokens=context.token_count, 
                    duration=llm_call_duration
                )

            # translates 1, 2 indexes to real record ids
            resolved = self._resolve_evidence_ids(
                raw_diagnosis.evidence_indices,
                context.used_results,
            )

            data = raw_diagnosis.model_dump(exclude={"evidence_indices"})
            data["evidences"] = resolved

            # if insufficient_evidence=True, confidence is necessarily low
            if raw_diagnosis.insufficient_evidence:
                data["confidence"] = DiagnosisConfidence.LOW

            diagnosis = IncidentDiagnosis.model_validate(data)
        except Exception as e:
            if tracer:
                tracer.record("agent_failed", error=str(e))
            raise

        if tracer:
            tracer.record("agent_completed", diagnosis=diagnosis)

        if session is not None:
            query_record = QueryRecord(
                model=self._generator.get_model_name(),
                pipeline_type=DocumentType.LOGS,
                question=question,
                contexts=[r.extract for r in context.used_results],
                diagnosis=diagnosis.model_dump(mode="json"),
                query_type=QueryType.DIAGNOSIS,
            )
            try:
                session.add(query_record)
                logger.info("Diagnosis query record added to DB")
                session.commit()
            except Exception:
                logger.error("SQL error during insertion of diagnosis query record to DB")
                raise

        return DiagnosisPipelineOutput(
            diagnosis=diagnosis,
            used_results=context.used_results,
            retrieved_results=[*evidence_logs, *evidence_docs],
            agent_trace=tracer.events if tracer is not None else None,
        )

    # ask for a simple text answer to the RAG
    def ask_question(
        self, 
        question: str, 
        top_k: int, 
        session: Session | None, 
        about_what: DocumentType,
        metadata_filters: dict[str, JsonValue | list[JsonValue]] | None = None,
        start_time: float | None = None,
        end_time: float | None = None
    ) -> ChatResponse:
        retr = self._get_retriever_from_type(about_what)
        results = retr.search(
            question, 
            nb_results=top_k,
            metadata_filters=metadata_filters,
            start_time=start_time,
            end_time=end_time 
        )
        context = self._context_builder.build(question, results)
        answer = self._generator.ask(context)
        # trace the request by adding it to the DB
        # mandatory for evaluating our RAG later
        # (we'll use traced requests and pass them to Ragas)
        if session is not None:
            doc_record = QueryRecord(
                model = self._generator.get_model_name(),
                pipeline_type = about_what,
                question = question,
                contexts = [r.extract for r in context.used_results],
                answer = answer,
                query_type = QueryType.TEXT
            )
            try:
                session.add(doc_record)
                logger.info("Query record added to DB")
                session.commit()
            except Exception:
                logger.error("SQL error during insertion of query record to DB")
                raise
        
        sources_record_ids = [r.record_id for r in context.used_results]
        return ChatResponse(answer = answer, sources = sources_record_ids)