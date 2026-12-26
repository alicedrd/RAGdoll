from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from ragdologist.types import JsonValue

GOLDEN_DATASET_SCHEMA_VERSION = "1.0"


class GoldenExpectedConstraints(BaseModel):
    metadata_filters: dict[str, JsonValue] = Field(default_factory=dict)
    start_time: datetime | None = None
    end_time: datetime | None = None


class GoldenBenchmarkRecord(BaseModel):
    """Unified query-level Golden Dataset record shared by retrieval, RAG, agentic, and future KG evals."""

    schema_version: str = GOLDEN_DATASET_SCHEMA_VERSION
    query_id: str
    scenario_id: str
    split: str | None = None
    question: str
    category: str | None = None
    difficulty: str | None = None
    tags: list[str] = Field(default_factory=list)
    expected_constraints: GoldenExpectedConstraints = Field(
        default_factory=GoldenExpectedConstraints
    )
    relevant_record_ids: list[str] = Field(default_factory=list)
    expected_findings: list[str] = Field(default_factory=list)
    expected_affected_services: list[str] = Field(default_factory=list)
    expected_insufficient_evidence: bool = False
    # Reserved optional hook for future knowledge-graph ground truth annotations.
    expected_graph: dict[str, Any] | None = None
