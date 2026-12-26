from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from ragdologist.models.logs.log_event import LogEvent, LogSeverity
from ragdologist.types import JsonValue

SCENARIO_SCHEMA_VERSION = "1.0"
INCIDENT_LOGS_SCHEMA_VERSION = "1.0"
BACKGROUND_LOGS_SCHEMA_VERSION = "1.0"
QUERIES_SCHEMA_VERSION = "1.0"
GROUND_TRUTHS_SCHEMA_VERSION = "1.0"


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


class LogPhase(StrEnum):
    SYMPTOM = "symptom"
    ERROR = "error"
    RETRY = "retry"
    CONSEQUENCE = "consequence"
    RECOVERY = "recovery"
    NORMAL = "normal"


class LogMetadataEntry(BaseModel):
    """Explicit key/value entry for Gemini structured output (avoids open dict schemas)."""

    key: str = Field(..., min_length=1)
    value: JsonValue


class IncidentLogDraft(BaseModel):
    """Single log event proposed by the LLM during Stage 2."""

    timestamp: datetime
    service: str = Field(..., min_length=1)
    severity: LogSeverity
    message: str = Field(..., min_length=5)
    phase: LogPhase
    metadata: list[LogMetadataEntry] = Field(default_factory=list)


class IncidentLogBatchDraft(BaseModel):
    """Chronological log sequence proposed by the LLM for one scenario."""

    logs: list[IncidentLogDraft] = Field(..., min_length=1)


class IncidentLogRecord(BaseModel):
    """Persisted incident log record wrapping the canonical LogEvent model."""

    record_id: str = Field(..., pattern=r"^inc-scn-\d{3,}-\d{3,}$")
    scenario_id: str = Field(..., pattern=r"^scn-\d{3,}$")
    environment: str = Field(..., min_length=1)
    phase: LogPhase
    event: LogEvent


class ScenarioWindow(BaseModel):
    """Deterministically assigned UTC time window for a single scenario."""

    scenario_id: str = Field(..., pattern=r"^scn-\d{3,}$")
    environment: str = Field(..., min_length=1)
    services: list[str] = Field(..., min_length=1)
    window_start: datetime
    window_end: datetime


class ScenarioSchedule(BaseModel):
    """Persisted schedule shared across Stages 2, 3, 4, and 5."""

    schema_version: str = INCIDENT_LOGS_SCHEMA_VERSION
    seed: int
    timeline_start: datetime
    timeline_end: datetime
    cooldown_minutes: int
    windows: dict[str, ScenarioWindow] = Field(default_factory=dict)


class ScenarioIncidentLogs(BaseModel):
    """Persisted Stage 2 working artifact (one JSON file per scenario)."""

    schema_version: str = INCIDENT_LOGS_SCHEMA_VERSION
    scenario_id: str = Field(..., pattern=r"^scn-\d{3,}$")
    environment: str = Field(..., min_length=1)
    window_start: datetime
    window_end: datetime
    review_status: ReviewStatus = ReviewStatus.PENDING
    review_notes: str | None = None
    generation_metadata: GenerationMetadata
    records: list[IncidentLogRecord] = Field(..., min_length=1)


class BackgroundLogTemplate(BaseModel):
    """Reusable deterministic template for synthetic background logs."""

    template_id: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    severity: LogSeverity
    message: str = Field(..., min_length=5)
    services: list[str] | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class BackgroundTemplateCatalog(BaseModel):
    """Versioned collection of background log templates."""

    version: str = Field(..., min_length=1)
    templates: list[BackgroundLogTemplate] = Field(..., min_length=1)


class BackgroundLogRecord(BaseModel):
    """Persisted background log record wrapping the canonical LogEvent model."""

    record_id: str = Field(..., pattern=r"^bg-\d{4,}$")
    environment: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    template_id: str = Field(..., min_length=1)
    event: LogEvent


class BackgroundLogsMetadata(BaseModel):
    """Traceability sidecar for a Stage 3 background log generation run."""

    schema_version: str = BACKGROUND_LOGS_SCHEMA_VERSION
    seed: int
    count: int
    timeline_start: datetime
    timeline_end: datetime
    buffer_minutes: int
    templates_version: str
    stack_name: str
    stack_version: str
    excluded_incident_windows: int
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class QueryCategory(StrEnum):
    """Primary investigation intent of a golden query."""

    ROOT_CAUSE = "root_cause"
    TIMELINE = "timeline"
    IMPACT = "impact"
    RECOVERY = "recovery"
    MULTI_HOP = "multi_hop"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class RetrievalTag(StrEnum):
    """Retrieval characteristics describing how a query exercises search."""

    SEMANTIC = "semantic"
    LEXICAL = "lexical"
    TEMPORAL = "temporal"
    METADATA_FILTERED = "metadata_filtered"
    MULTI_HOP = "multi_hop"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class QueryDifficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class GoldenQueryDraft(BaseModel):
    """Single investigation question proposed by the LLM during Stage 4."""

    question: str = Field(..., min_length=8, max_length=300)
    category: QueryCategory
    difficulty: QueryDifficulty
    tags: list[RetrievalTag] = Field(..., min_length=1)


class GoldenQueryBatchDraft(BaseModel):
    """Batch of diverse questions proposed by the LLM for one scenario."""

    queries: list[GoldenQueryDraft] = Field(..., min_length=1)


class GoldenQueryRecord(BaseModel):
    """Persisted Stage 4 golden query (ground truth lives strictly in Stage 5)."""

    query_id: str = Field(..., pattern=r"^q-\d{3,}$")
    scenario_id: str = Field(..., pattern=r"^scn-\d{3,}$")
    question: str = Field(..., min_length=8, max_length=300)
    category: QueryCategory
    difficulty: QueryDifficulty
    tags: list[RetrievalTag] = Field(..., min_length=1)


class ScenarioGoldenQueries(BaseModel):
    """Persisted Stage 4 working artifact (one JSON file per scenario)."""

    schema_version: str = QUERIES_SCHEMA_VERSION
    scenario_id: str = Field(..., pattern=r"^scn-\d{3,}$")
    review_status: ReviewStatus = ReviewStatus.PENDING
    review_notes: str | None = None
    generation_metadata: GenerationMetadata
    queries: list[GoldenQueryRecord] = Field(..., min_length=1)


class ExpectedConstraintsDraft(BaseModel):
    """Explicit temporal and metadata filters implied by a question (Gemini-safe)."""

    metadata_filters: list[LogMetadataEntry] = Field(default_factory=list)
    start_time: datetime | None = None
    end_time: datetime | None = None


class ExpectedConstraints(BaseModel):
    """Persisted expected temporal and metadata constraints for a query."""

    metadata_filters: dict[str, JsonValue] = Field(default_factory=dict)
    start_time: datetime | None = None
    end_time: datetime | None = None


class GroundTruthDraft(BaseModel):
    """Ground truth annotation proposed by the LLM for one golden query."""

    query_id: str = Field(..., pattern=r"^q-\d{3,}$")
    relevant_record_ids: list[str] = Field(default_factory=list)
    expected_findings: list[str] = Field(..., min_length=1)
    expected_affected_services: list[str] = Field(default_factory=list)
    expected_constraints: ExpectedConstraintsDraft = Field(
        default_factory=ExpectedConstraintsDraft
    )
    expected_insufficient_evidence: bool


class GroundTruthBatchDraft(BaseModel):
    """Batch of ground truth proposals for all queries of a single scenario."""

    ground_truths: list[GroundTruthDraft] = Field(..., min_length=1)


class GroundTruthRecord(BaseModel):
    """Persisted Stage 5 ground truth annotation (uses expected_findings list, no ground_truth str)."""

    query_id: str = Field(..., pattern=r"^q-\d{3,}$")
    scenario_id: str = Field(..., pattern=r"^scn-\d{3,}$")
    relevant_record_ids: list[str] = Field(default_factory=list)
    expected_findings: list[str] = Field(..., min_length=1)
    expected_affected_services: list[str] = Field(default_factory=list)
    expected_constraints: ExpectedConstraints = Field(
        default_factory=ExpectedConstraints
    )
    expected_insufficient_evidence: bool


class ScenarioGroundTruths(BaseModel):
    """Persisted Stage 5 working artifact (one JSON file per scenario)."""

    schema_version: str = GROUND_TRUTHS_SCHEMA_VERSION
    scenario_id: str = Field(..., pattern=r"^scn-\d{3,}$")
    review_status: ReviewStatus = ReviewStatus.PENDING
    review_notes: str | None = None
    generation_metadata: GenerationMetadata
    ground_truths: list[GroundTruthRecord] = Field(..., min_length=1)
