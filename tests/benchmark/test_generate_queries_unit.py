from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from ragdologist.cli import app as root_app
from ragdologist.evaluation.benchmark_gen.io import (
    load_all_queries,
    next_query_number,
    save_incident_logs,
    save_scenario,
)
from ragdologist.evaluation.benchmark_gen.models import (
    GenerationMetadata,
    GoldenQueryBatchDraft,
    GoldenQueryDraft,
    IncidentLogRecord,
    LogPhase,
    QueryCategory,
    QueryDifficulty,
    RetrievalTag,
    ReviewStatus,
    Scenario,
    ScenarioCategory,
    ScenarioComplexity,
    ScenarioIncidentLogs,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_queries import (
    generate_queries_batch,
    generate_queries_for_scenario,
)
from ragdologist.models.logs.log_event import LogEvent, LogSeverity


def _make_scenario(scenario_id: str, **overrides) -> Scenario:
    payload = {
        "scenario_id": scenario_id,
        "title": "orders-svc DB pool exhaustion in prod",
        "description": "High checkout traffic exhausted the inventory-db connection pool.",
        "category": ScenarioCategory.MULTI_SERVICE_FAILURE,
        "complexity": ScenarioComplexity.MODERATE,
        "environment": "prod",
        "services": ["orders-svc", "inventory-db"],
        "incident_context": "Traffic spiked 3x causing connection timeouts.",
        "expected_behavior": "Graceful load shedding under peak load.",
        "temporal_pattern": "Spike, ~15 min errors, gradual recovery.",
        "has_recovery": True,
        "is_incident": True,
        "review_status": ReviewStatus.APPROVED,
        "generation_metadata": GenerationMetadata(
            model="gemini-2.5-flash",
            prompt_version="v1.2",
            temperature=0.8,
            stack_name="acme-commerce",
            stack_version="1.0",
        ),
    }
    payload.update(overrides)
    return Scenario(**payload)


def _make_incident_logs(scenario: Scenario, *, count: int = 2, status: ReviewStatus = ReviewStatus.APPROVED) -> ScenarioIncidentLogs:
    t0 = datetime(2026, 12, 10, 9, 0, 0, tzinfo=UTC)
    records = [
        IncidentLogRecord(
            record_id=f"inc-{scenario.scenario_id}-{i:03d}",
            scenario_id=scenario.scenario_id,
            environment=scenario.environment,
            phase=LogPhase.ERROR,
            event=LogEvent(
                timestamp=t0 + timedelta(minutes=i),
                service=scenario.services[i % len(scenario.services)],
                severity=LogSeverity.ERROR,
                message=f"Simulated error event {i}",
            ),
        )
        for i in range(1, count + 1)
    ]
    return ScenarioIncidentLogs(
        scenario_id=scenario.scenario_id,
        environment=scenario.environment,
        window_start=t0,
        window_end=t0 + timedelta(minutes=30),
        review_status=status,
        generation_metadata=GenerationMetadata(
            model="gemini-2.5-flash",
            prompt_version="v1.0",
            temperature=0.4,
            stack_name="acme-commerce",
            stack_version="1.0",
        ),
        records=records,
    )


def _make_generator(drafts: list[GoldenQueryBatchDraft]) -> MagicMock:
    gen = MagicMock()
    gen.get_model_name.return_value = "gemini-2.5-flash"
    gen.generate_structured.side_effect = drafts
    return gen


def test_generate_queries_assigns_sequential_ids_and_deduplicates_tags():
    sc = _make_scenario("scn-001")
    logs = _make_incident_logs(sc, count=2)
    draft = GoldenQueryBatchDraft(
        queries=[
            GoldenQueryDraft(
                question="What caused checkout requests to fail in prod on Dec 10?",
                category=QueryCategory.ROOT_CAUSE,
                difficulty=QueryDifficulty.EASY,
                tags=[RetrievalTag.SEMANTIC, RetrievalTag.TEMPORAL, RetrievalTag.SEMANTIC],
            ),
            GoldenQueryDraft(
                question="Which commit introduced the connection pool regression?",
                category=QueryCategory.INSUFFICIENT_EVIDENCE,
                difficulty=QueryDifficulty.HARD,
                tags=[RetrievalTag.INSUFFICIENT_EVIDENCE],
            ),
        ]
    )
    gen = _make_generator([draft])

    res = generate_queries_for_scenario(
        gen, scenario=sc, incident_logs=logs, start_query_num=5, temperature=0.7
    )

    assert res.review_status == ReviewStatus.PENDING
    assert res.generation_metadata.temperature == 0.7
    assert [q.query_id for q in res.queries] == ["q-005", "q-006"]
    assert res.queries[0].tags == [RetrievalTag.SEMANTIC, RetrievalTag.TEMPORAL]


def test_generate_queries_rejects_duplicate_questions():
    sc = _make_scenario("scn-001")
    logs = _make_incident_logs(sc)
    draft = GoldenQueryBatchDraft(
        queries=[
            GoldenQueryDraft(
                question="Why did checkout fail in prod?",
                category=QueryCategory.ROOT_CAUSE,
                difficulty=QueryDifficulty.EASY,
                tags=[RetrievalTag.SEMANTIC],
            ),
            GoldenQueryDraft(
                question="  why did checkout fail   in prod? ",
                category=QueryCategory.IMPACT,
                difficulty=QueryDifficulty.MEDIUM,
                tags=[RetrievalTag.SEMANTIC],
            ),
        ]
    )
    with pytest.raises(ValueError, match="Duplicate question"):
        generate_queries_for_scenario(
            _make_generator([draft]), scenario=sc, incident_logs=logs, start_query_num=1
        )


def test_generate_queries_rejects_recovery_when_has_recovery_false():
    sc = _make_scenario("scn-001", has_recovery=False)
    logs = _make_incident_logs(sc)
    draft = GoldenQueryBatchDraft(
        queries=[
            GoldenQueryDraft(
                question="How did orders-svc recover from the outage?",
                category=QueryCategory.RECOVERY,
                difficulty=QueryDifficulty.MEDIUM,
                tags=[RetrievalTag.SEMANTIC],
            )
        ]
    )
    with pytest.raises(ValueError, match="has_recovery=False"):
        generate_queries_for_scenario(
            _make_generator([draft]), scenario=sc, incident_logs=logs, start_query_num=1
        )


def test_generate_queries_rejects_missing_insufficient_evidence_tag():
    sc = _make_scenario("scn-001")
    logs = _make_incident_logs(sc)
    draft = GoldenQueryBatchDraft(
        queries=[
            GoldenQueryDraft(
                question="Who merged the PR that triggered this outage?",
                category=QueryCategory.INSUFFICIENT_EVIDENCE,
                difficulty=QueryDifficulty.HARD,
                tags=[RetrievalTag.SEMANTIC],
            )
        ]
    )
    with pytest.raises(ValueError, match="missing 'insufficient_evidence' tag"):
        generate_queries_for_scenario(
            _make_generator([draft]), scenario=sc, incident_logs=logs, start_query_num=1
        )


def test_generate_queries_batch_only_uses_approved_pairs_and_continues_ids(tmp_path: Path):
    sc_dir = tmp_path / "scenarios"
    logs_dir = tmp_path / "incident_logs"
    out_dir = tmp_path / "queries"

    s1 = _make_scenario("scn-001", review_status=ReviewStatus.APPROVED)
    s2 = _make_scenario("scn-002", review_status=ReviewStatus.APPROVED)
    s3 = _make_scenario("scn-003", review_status=ReviewStatus.PENDING)
    for s in (s1, s2, s3):
        save_scenario(s, sc_dir)

    save_incident_logs(_make_incident_logs(s1, status=ReviewStatus.APPROVED), logs_dir)
    save_incident_logs(_make_incident_logs(s2, status=ReviewStatus.PENDING), logs_dir)
    save_incident_logs(_make_incident_logs(s3, status=ReviewStatus.APPROVED), logs_dir)

    draft = GoldenQueryBatchDraft(
        queries=[
            GoldenQueryDraft(
                question="What caused the DB pool exhaustion in prod?",
                category=QueryCategory.ROOT_CAUSE,
                difficulty=QueryDifficulty.EASY,
                tags=[RetrievalTag.SEMANTIC],
            ),
            GoldenQueryDraft(
                question="Which services saw cascading errors?",
                category=QueryCategory.IMPACT,
                difficulty=QueryDifficulty.MEDIUM,
                tags=[RetrievalTag.MULTI_HOP],
            ),
        ]
    )
    saved = generate_queries_batch(
        _make_generator([draft]),
        scenarios_dir=sc_dir,
        incident_logs_dir=logs_dir,
        output_dir=out_dir,
        per_scenario=2,
    )

    assert [p.name for p in saved] == ["scn-001.json"]
    assert next_query_number(out_dir) == 3
    all_q = load_all_queries(out_dir)
    assert [q.query_id for q in all_q[0].queries] == ["q-001", "q-002"]


def test_cli_stage4_help():
    runner = CliRunner()
    res_gen = runner.invoke(root_app, ["eval", "generate", "queries", "--help"])
    assert res_gen.exit_code == 0
    assert "--per-scenario" in res_gen.output
    assert "--temperature" in res_gen.output

    res_rev = runner.invoke(root_app, ["eval", "review", "queries", "--help"])
    assert res_rev.exit_code == 0
    assert "--status" in res_rev.output
    assert "--id" in res_rev.output
