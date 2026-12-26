from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from ragdologist.cli import app as root_app
from ragdologist.evaluation.benchmark_gen.io import (
    load_all_ground_truths,
    save_incident_logs,
    save_queries,
    save_scenario,
)
from ragdologist.evaluation.benchmark_gen.models import (
    ExpectedConstraintsDraft,
    GenerationMetadata,
    GoldenQueryRecord,
    GroundTruthBatchDraft,
    GroundTruthDraft,
    IncidentLogRecord,
    LogMetadataEntry,
    LogPhase,
    QueryCategory,
    QueryDifficulty,
    RetrievalTag,
    ReviewStatus,
    Scenario,
    ScenarioCategory,
    ScenarioComplexity,
    ScenarioGoldenQueries,
    ScenarioIncidentLogs,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_ground_truths import (
    generate_ground_truths_batch,
    generate_ground_truths_for_scenario,
)
from ragdologist.models.logs.log_event import LogEvent, LogSeverity


def _make_scenario(scenario_id: str = "scn-001", status: ReviewStatus = ReviewStatus.APPROVED) -> Scenario:
    return Scenario(
        scenario_id=scenario_id,
        title="orders-svc DB pool exhaustion in prod",
        description="High checkout traffic exhausted inventory-db connections.",
        category=ScenarioCategory.MULTI_SERVICE_FAILURE,
        complexity=ScenarioComplexity.MODERATE,
        environment="prod",
        services=["orders-svc", "inventory-db"],
        incident_context="Traffic spiked 3x causing connection timeouts.",
        expected_behavior="Graceful load shedding under peak load.",
        temporal_pattern="Spike, ~15 min errors, gradual recovery.",
        has_recovery=True,
        is_incident=True,
        review_status=status,
        generation_metadata=GenerationMetadata(
            model="gemini-2.5-flash",
            prompt_version="v1.2",
            temperature=0.8,
            stack_name="acme-commerce",
            stack_version="1.0",
        ),
    )


def _make_logs(scenario: Scenario, status: ReviewStatus = ReviewStatus.APPROVED) -> ScenarioIncidentLogs:
    t0 = datetime(2026, 12, 10, 9, 0, 0, tzinfo=UTC)
    return ScenarioIncidentLogs(
        scenario_id=scenario.scenario_id,
        environment=scenario.environment,
        window_start=t0,
        window_end=t0 + timedelta(minutes=30),
        review_status=status,
        generation_metadata=GenerationMetadata(
            model="gemini-2.5-flash", prompt_version="v1.0", temperature=0.4
        ),
        records=[
            IncidentLogRecord(
                record_id=f"inc-{scenario.scenario_id}-001",
                scenario_id=scenario.scenario_id,
                environment=scenario.environment,
                phase=LogPhase.ERROR,
                event=LogEvent(
                    timestamp=t0 + timedelta(minutes=2),
                    service="orders-svc",
                    severity=LogSeverity.ERROR,
                    message="Pool exhausted",
                ),
            ),
            IncidentLogRecord(
                record_id=f"inc-{scenario.scenario_id}-002",
                scenario_id=scenario.scenario_id,
                environment=scenario.environment,
                phase=LogPhase.RECOVERY,
                event=LogEvent(
                    timestamp=t0 + timedelta(minutes=12),
                    service="inventory-db",
                    severity=LogSeverity.INFO,
                    message="Connections stabilized",
                ),
            ),
        ],
    )


def _make_queries(
    scenario: Scenario,
    status: ReviewStatus = ReviewStatus.APPROVED,
    start_qid: int = 1,
) -> ScenarioGoldenQueries:
    return ScenarioGoldenQueries(
        scenario_id=scenario.scenario_id,
        review_status=status,
        generation_metadata=GenerationMetadata(
            model="gemini-2.5-flash", prompt_version="v1.0", temperature=0.7
        ),
        queries=[
            GoldenQueryRecord(
                query_id=f"q-{start_qid:03d}",
                scenario_id=scenario.scenario_id,
                question="What caused checkout failures in prod?",
                category=QueryCategory.ROOT_CAUSE,
                difficulty=QueryDifficulty.EASY,
                tags=[RetrievalTag.SEMANTIC, RetrievalTag.METADATA_FILTERED],
            ),
            GoldenQueryRecord(
                query_id=f"q-{start_qid + 1:03d}",
                scenario_id=scenario.scenario_id,
                question="Which commit introduced the bug?",
                category=QueryCategory.INSUFFICIENT_EVIDENCE,
                difficulty=QueryDifficulty.HARD,
                tags=[RetrievalTag.INSUFFICIENT_EVIDENCE],
            ),
        ],
    )


def _make_generator(draft: GroundTruthBatchDraft) -> MagicMock:
    gen = MagicMock()
    gen.get_model_name.return_value = "gemini-2.5-flash"
    gen.generate_structured.return_value = draft
    return gen


def test_generate_ground_truths_validates_and_orders():
    sc = _make_scenario()
    logs = _make_logs(sc)
    qs = _make_queries(sc)
    draft = GroundTruthBatchDraft(
        ground_truths=[
            GroundTruthDraft(
                query_id="q-002",
                relevant_record_ids=[],
                expected_findings=["No commit SHA is recorded in the logs."],
                expected_affected_services=[],
                expected_insufficient_evidence=True,
            ),
            GroundTruthDraft(
                query_id="q-001",
                relevant_record_ids=["inc-scn-001-001"],
                expected_findings=["orders-svc hit a connection pool exhaustion error."],
                expected_affected_services=["orders-svc"],
                expected_constraints=ExpectedConstraintsDraft(
                    metadata_filters=[LogMetadataEntry(key="environment", value="prod")]
                ),
                expected_insufficient_evidence=False,
            ),
        ]
    )
    gen = _make_generator(draft)

    res = generate_ground_truths_for_scenario(
        gen, scenario=sc, incident_logs=logs, queries=qs, temperature=0.1
    )

    assert res.review_status == ReviewStatus.PENDING
    assert res.generation_metadata.temperature == 0.1
    assert [gt.query_id for gt in res.ground_truths] == ["q-001", "q-002"]
    assert res.ground_truths[0].expected_constraints.metadata_filters == {"environment": "prod"}


def test_generate_ground_truths_rejects_unknown_record_id():
    sc = _make_scenario()
    logs = _make_logs(sc)
    qs = _make_queries(sc)
    draft = GroundTruthBatchDraft(
        ground_truths=[
            GroundTruthDraft(
                query_id="q-001",
                relevant_record_ids=["inc-scn-001-999"],
                expected_findings=["Hallucinated log reference."],
                expected_affected_services=["orders-svc"],
                expected_insufficient_evidence=False,
            ),
            GroundTruthDraft(
                query_id="q-002",
                relevant_record_ids=[],
                expected_findings=["Missing commit SHA."],
                expected_affected_services=[],
                expected_insufficient_evidence=True,
            ),
        ]
    )
    with pytest.raises(ValueError, match="unknown record_id"):
        generate_ground_truths_for_scenario(
            _make_generator(draft), scenario=sc, incident_logs=logs, queries=qs
        )


def test_generate_ground_truths_rejects_unknown_service():
    sc = _make_scenario()
    logs = _make_logs(sc)
    qs = _make_queries(sc)
    draft = GroundTruthBatchDraft(
        ground_truths=[
            GroundTruthDraft(
                query_id="q-001",
                relevant_record_ids=["inc-scn-001-001"],
                expected_findings=["Pool exhausted."],
                expected_affected_services=["nonexistent-svc"],
                expected_insufficient_evidence=False,
            ),
            GroundTruthDraft(
                query_id="q-002",
                relevant_record_ids=[],
                expected_findings=["Missing commit SHA."],
                expected_affected_services=[],
                expected_insufficient_evidence=True,
            ),
        ]
    )
    with pytest.raises(ValueError, match="nonexistent-svc"):
        generate_ground_truths_for_scenario(
            _make_generator(draft), scenario=sc, incident_logs=logs, queries=qs
        )


def test_generate_ground_truths_rejects_insufficient_evidence_mismatch():
    sc = _make_scenario()
    logs = _make_logs(sc)
    qs = _make_queries(sc)
    draft = GroundTruthBatchDraft(
        ground_truths=[
            GroundTruthDraft(
                query_id="q-001",
                relevant_record_ids=["inc-scn-001-001"],
                expected_findings=["Pool exhausted."],
                expected_affected_services=["orders-svc"],
                expected_insufficient_evidence=False,
            ),
            GroundTruthDraft(
                query_id="q-002",
                relevant_record_ids=["inc-scn-001-001"],
                expected_findings=["Wrongly marked sufficient."],
                expected_affected_services=[],
                expected_insufficient_evidence=False,
            ),
        ]
    )
    with pytest.raises(ValueError, match="expected_insufficient_evidence=False"):
        generate_ground_truths_for_scenario(
            _make_generator(draft), scenario=sc, incident_logs=logs, queries=qs
        )


def test_generate_ground_truths_batch_requires_all_three_approved(tmp_path: Path):
    sc_dir = tmp_path / "scenarios"
    logs_dir = tmp_path / "incident_logs"
    q_dir = tmp_path / "queries"
    out_dir = tmp_path / "ground_truths"

    s1 = _make_scenario("scn-001", status=ReviewStatus.APPROVED)
    s2 = _make_scenario("scn-002", status=ReviewStatus.APPROVED)
    save_scenario(s1, sc_dir)
    save_scenario(s2, sc_dir)
    save_incident_logs(_make_logs(s1, status=ReviewStatus.APPROVED), logs_dir)
    save_incident_logs(_make_logs(s2, status=ReviewStatus.APPROVED), logs_dir)
    save_queries(_make_queries(s1, status=ReviewStatus.APPROVED, start_qid=1), q_dir)
    save_queries(_make_queries(s2, status=ReviewStatus.PENDING, start_qid=3), q_dir)

    draft = GroundTruthBatchDraft(
        ground_truths=[
            GroundTruthDraft(
                query_id="q-001",
                relevant_record_ids=["inc-scn-001-001"],
                expected_findings=["Pool exhausted."],
                expected_affected_services=["orders-svc"],
                expected_insufficient_evidence=False,
            ),
            GroundTruthDraft(
                query_id="q-002",
                relevant_record_ids=[],
                expected_findings=["No commit SHA in logs."],
                expected_affected_services=[],
                expected_insufficient_evidence=True,
            ),
        ]
    )
    saved = generate_ground_truths_batch(
        _make_generator(draft),
        scenarios_dir=sc_dir,
        incident_logs_dir=logs_dir,
        queries_dir=q_dir,
        output_dir=out_dir,
    )

    assert [p.name for p in saved] == ["scn-001.json"]
    all_gt = load_all_ground_truths(out_dir)
    assert len(all_gt) == 1
    assert len(all_gt[0].ground_truths) == 2


def test_cli_stage5_help():
    runner = CliRunner()
    res_gen = runner.invoke(root_app, ["eval", "generate", "ground-truths", "--help"])
    assert res_gen.exit_code == 0
    assert "--temperature" in res_gen.output
    assert "--queries-dir" in res_gen.output

    res_rev = runner.invoke(root_app, ["eval", "review", "ground-truths", "--help"])
    assert res_rev.exit_code == 0
    assert "--status" in res_rev.output
    assert "--id" in res_rev.output
