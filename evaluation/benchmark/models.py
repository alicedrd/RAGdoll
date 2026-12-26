from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field

SCENARIO_SCHEMA_VERSION = "1.0"


class ReviewStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    SKIPPED = "skipped"


class ScenarioCategory(StrEnum):
    APPLICATION_INCIDENT = "application_incident"
    SERVICE_DEGRADATION = "service_degradation"
    CONFIGURATION_ISSUE = "configuration_issue"
    MULTI_SERVICE_FAILURE = "multi_service_failure"
    NORMAL_OPERATION = "normal_operation"


class ScenarioComplexity(StrEnum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class GenerationMetadata(BaseModel):
    model: str
    prompt_version: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    temperature: float | None = None


class ScenarioDraft(BaseModel):
    """Structured output schema proposed by the LLM during Stage 1."""

    title: str = Field(..., min_length=5, max_length=160)
    description: str = Field(..., min_length=20)
    category: ScenarioCategory
    complexity: ScenarioComplexity
    environment: str = Field(..., min_length=1)
    services: list[str] = Field(..., min_length=1)
    incident_context: str = Field(..., min_length=10)
    expected_behavior: str = Field(..., min_length=10)
    temporal_pattern: str = Field(..., min_length=5)
    has_recovery: bool
    is_incident: bool


class Scenario(ScenarioDraft):
    """Persisted Stage 1 scenario artifact with stable ID, metadata, and review state."""

    schema_version: str = SCENARIO_SCHEMA_VERSION
    scenario_id: str = Field(..., pattern=r"^scn-\d{3,}$")
    review_status: ReviewStatus = ReviewStatus.PENDING
    review_notes: str | None = None
    generation_metadata: GenerationMetadata
