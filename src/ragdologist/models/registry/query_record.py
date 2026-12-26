from datetime import datetime
from enum import StrEnum

from sqlalchemy import JSON, Boolean, DateTime, Enum, Float, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from ragdologist.models.api.diagnosis import RawLLMIncidentDiagnosis
from ragdologist.types import DocumentType, JsonValue

from .decl_base import AppDeclarativeBase


class QueryType(StrEnum):
    TEXT = "text"
    DIAGNOSIS = "diagnosis"

class QueryRecord(AppDeclarativeBase):
    """
    Traces a classic RAG query.
    Queries are first stored with metrics fields at None,
    then are eventually updated later when Ragas will evaluate this query.
    """
    
    __tablename__ = "query_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model: Mapped[str] = mapped_column(String(50), nullable=False)
    pipeline_type: Mapped[DocumentType] = mapped_column(String(50), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    contexts: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    diagnosis: Mapped[dict[str, JsonValue] | None] = mapped_column(JSON, nullable=True)
    query_type: Mapped[QueryType] = mapped_column(String(50), nullable=False)
    
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    
    # ragas metrics, null at query insertion
    context_utilization: Mapped[float | None] = mapped_column(Float, nullable=True)
    faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    answer_relevancy: Mapped[float | None] = mapped_column(Float, nullable=True)
    evaluated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
