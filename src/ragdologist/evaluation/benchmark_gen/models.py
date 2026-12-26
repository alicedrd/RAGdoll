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


class ServiceSpec(BaseModel):
    name: str = Field(..., min_length=1)
    role: str = Field(..., min_length=1)
    tech: str = Field(..., min_length=1)
    dependencies: list[str] = Field(default_factory=list)


class StackContext(BaseModel):
    """Shared application topology grounding all benchmark stages."""

    name: str = Field(..., min_length=1)
    version: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    environments: list[str] = Field(..., min_length=1)
    services: list[ServiceSpec] = Field(..., min_length=1)

    @property
    def service_names(self) -> set[str]:
        return {s.name for s in self.services}


class GenerationMetadata(BaseModel):
    model: str
    prompt_version: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    temperature: float | None = None
    stack_name: str | None = None
    stack_version: str | None = None


class ScenarioDraft(BaseModel):
    """Structured output schema proposed by the LLM during Stage 1."""

    category: ScenarioCategory
    complexity: ScenarioComplexity
    environment: str = Field(..., min_length=1)
    services: list[str] = Field(..., min_length=1)
    incident_context: str = Field(..., min_length=10)
    description: str = Field(..., min_length=20)
    expected_behavior: str = Field(..., min_length=10)
    temporal_pattern: str = Field(..., min_length=5)
    has_recovery: bool
    is_incident: bool
    # Generated last so the title summarizes the grounded services & context
    # instead of committing to an ungrounded name/exception up front.
    title: str = Field(..., min_length=5, max_length=160)


class Scenario(ScenarioDraft):
    """Persisted Stage 1 scenario artifact with stable ID, metadata, and review state."""

    schema_version: str = SCENARIO_SCHEMA_VERSION
    scenario_id: str = Field(..., pattern=r"^scn-\d{3,}$")
    review_status: ReviewStatus = ReviewStatus.PENDING
    review_notes: str | None = None
    generation_metadata: GenerationMetadata
