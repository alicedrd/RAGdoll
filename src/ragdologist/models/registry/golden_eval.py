from datetime import datetime

from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, func

from ragdologist.models.pipeline_type import PipelineType
from ragdologist.models.registry.decl_base import AppDeclarativeBase


class GoldenEvalQueryRecord(AppDeclarativeBase):
    """
    Represents a record of a query and its metrics, 
    evaluated during a Ragas pass from the golden dataset.
    The additional metric here missing from the base QueryRecord
    is correctly_declined.
    """
    
    __tablename__ = "golden_eval_query_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    
    # id in golden_eval_run.py
    run_id: Mapped[int] = mapped_column(ForeignKey("golden_eval_runs.id", ondelete="CASCADE"))
    # question id in golden_dataset.json
    question_id: Mapped[int] = mapped_column(Integer, nullable=False)
    
    # some questions are supposed to be unanswerable using only the ingested paper
    is_answerable: Mapped[bool] = mapped_column(Boolean, nullable=False)
    model: Mapped[str] = mapped_column(String(50), nullable=False)
    # ingestion pipeline type (eg raw parse vs pdf2markdown parse)
    pipeline_type: Mapped[PipelineType] = mapped_column(String(50), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    contexts: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    
    # ragas metrics
    context_utilization: Mapped[float | None] = mapped_column(Float, nullable=True)
    faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    answer_relevancy: Mapped[float | None] = mapped_column(Float, nullable=True)
    # the model did decline an unanswerable (is_answerable=False) question
    correctly_declined: Mapped[bool] = mapped_column(Boolean, nullable=False)
    evaluated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    
    # link to GoldenEvalRun related obj (by run_id)
    run: Mapped["GoldenEvalRun"] = relationship(back_populates="results")


class GoldenEvalRun(AppDeclarativeBase):
    """
    Represents the results of a evaluation run on the golden dataset.
    """
    
    __tablename__ = "golden_eval_runs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    pipeline_version: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)
    avg_faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_answer_relevancy: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_context_recall: Mapped[float | None] = mapped_column(Float, nullable=True)
    # nb of declined ("I don't know") unanswerable questions / nb of unanswerable questions
    refusal_rate: Mapped[float | None] = mapped_column(Float, nullable=True)

    results: Mapped[list["GoldenEvalQueryRecord"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan"
    )