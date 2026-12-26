from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from ragdologist.cli import app as root_app
from ragdologist.evaluation.benchmark_gen.io import (
    load_incident_logs,
    load_schedule,
    load_stack_context,
    save_scenario,
)
from ragdologist.evaluation.benchmark_gen.models import (
    GenerationMetadata,
    IncidentLogBatchDraft,
    IncidentLogDraft,
    LogMetadataEntry,
    LogPhase,
    ReviewStatus,
    Scenario,
    ScenarioCategory,
    ScenarioComplexity,
    ScenarioWindow,
    StackContext,
)
from ragdologist.evaluation.benchmark_gen.scheduler import schedule_scenarios
from ragdologist.evaluation.benchmark_gen.stages.generate_incident_logs import (
    generate_incident_logs_batch,
    generate_incident_logs_for_scenario,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_scenarios import (
    DEFAULT_STACK_PATH,
)
from ragdologist.models.logs.log_event import LogSeverity


@pytest.fixture
def stack() -> StackContext:
    return load_stack_context(DEFAULT_STACK_PATH)


def _make_scenario(scenario_id: str, **overrides) -> Scenario:
    payload = {
        "scenario_id": scenario_id,
        "title": f"Scenario {scenario_id} checkout timeout",
        "description": "Orders service failed to acquire connections from inventory-db during peak load.",
        "category": ScenarioCategory.MULTI_SERVICE_FAILURE,
        "complexity": ScenarioComplexity.MODERATE,
        "environment": "prod",
        "services": ["orders-svc", "inventory-db"],
        "incident_context": "Traffic spiked 3x and exhausted the database connection pool.",
        "expected_behavior": "Checkout requests return HTTP 503 until concurrency drops.",
        "temporal_pattern": "Spike, sustained errors for ~15 min, gradual recovery.",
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


def _make_window(scenario: Scenario) -> ScenarioWindow:
    start = datetime(2026, 12, 10, 9, 0, 0, tzinfo=UTC)
    return ScenarioWindow(
        scenario_id=scenario.scenario_id,
        environment=scenario.environment,
        services=list(scenario.services),
        window_start=start,
        window_end=start + timedelta(minutes=30),
    )


def _make_generator(drafts: list[IncidentLogBatchDraft]) -> MagicMock:
    gen = MagicMock()
    gen.get_model_name.return_value = "gemini-2.5-flash"
    gen.generate_structured.side_effect = drafts
    return gen


def test_scheduler_is_reproducible_and_prevents_overlap():
    s1 = _make_scenario("scn-001", services=["orders-svc", "inventory-db"])
    s2 = _make_scenario("scn-002", services=["orders-svc"])
    s3 = _make_scenario("scn-003", services=["inventory-db"], environment="prod")

    sched_a = schedule_scenarios([s1, s2, s3], seed=7, cooldown_minutes=60)
    sched_b = schedule_scenarios([s1, s2, s3], seed=7, cooldown_minutes=60)
    assert sched_a.model_dump() == sched_b.model_dump()

    # Every pair sharing (env, service) must have >= 60 min gap
    w1 = sched_a.windows["scn-001"]
    w2 = sched_a.windows["scn-002"]
    w3 = sched_a.windows["scn-003"]
    for a, b in ((w1, w2), (w1, w3)):
        gap = max(a.window_start - b.window_end, b.window_start - a.window_end)
        assert gap >= timedelta(minutes=60)


def test_scheduler_preserves_existing_windows():
    s1 = _make_scenario("scn-001")
    s2 = _make_scenario("scn-002")

    sched_1 = schedule_scenarios([s1], seed=42)
    sched_2 = schedule_scenarios([s1, s2], existing_schedule=sched_1)

    assert sched_2.windows["scn-001"] == sched_1.windows["scn-001"]
    assert "scn-002" in sched_2.windows


def test_generate_incident_logs_sorts_and_assigns_deterministic_ids(stack: StackContext):
    scenario = _make_scenario("scn-001")
    window = _make_window(scenario)

    # Deliberately out of chronological order
    draft = IncidentLogBatchDraft(
        logs=[
            IncidentLogDraft(
                timestamp=window.window_start + timedelta(minutes=10),
                service="orders-svc",
                severity=LogSeverity.ERROR,
                message="DB pool timeout waiting for free connection",
                phase=LogPhase.ERROR,
                metadata=[
                    LogMetadataEntry(key="request_id", value="req-101"),
                    LogMetadataEntry(key="status_code", value=503),
                ],
            ),
            IncidentLogDraft(
                timestamp=window.window_start + timedelta(minutes=2),
                service="inventory-db",
                severity=LogSeverity.WARNING,
                message="Active connection count reached 90% of max_connections",
                phase=LogPhase.SYMPTOM,
                metadata=[LogMetadataEntry(key="connections", value=90)],
            ),
        ]
    )
    gen = _make_generator([draft])

    result = generate_incident_logs_for_scenario(
        gen,
        scenario=scenario,
        window=window,
        stack=stack,
        temperature=0.4,
    )

    assert result.review_status == ReviewStatus.PENDING
    assert result.generation_metadata.temperature == 0.4
    assert [r.record_id for r in result.records] == ["inc-scn-001-001", "inc-scn-001-002"]
    assert result.records[0].event.service == "inventory-db"
    assert result.records[1].event.metadata == {"request_id": "req-101", "status_code": 503}


def test_generate_incident_logs_rejects_out_of_window_timestamp(stack: StackContext):
    scenario = _make_scenario("scn-001")
    window = _make_window(scenario)
    draft = IncidentLogBatchDraft(
        logs=[
            IncidentLogDraft(
                timestamp=window.window_end + timedelta(minutes=5),
                service="orders-svc",
                severity=LogSeverity.ERROR,
                message="Timeout after window ended",
                phase=LogPhase.ERROR,
            )
        ]
    )
    gen = _make_generator([draft])

    with pytest.raises(ValueError, match="outside window"):
        generate_incident_logs_for_scenario(
            gen, scenario=scenario, window=window, stack=stack
        )


def test_generate_incident_logs_rejects_error_for_normal_operation(stack: StackContext):
    scenario = _make_scenario(
        "scn-001",
        category=ScenarioCategory.NORMAL_OPERATION,
        is_incident=False,
        has_recovery=False,
        services=["catalog-svc"],
    )
    window = _make_window(scenario)
    draft = IncidentLogBatchDraft(
        logs=[
            IncidentLogDraft(
                timestamp=window.window_start + timedelta(minutes=5),
                service="catalog-svc",
                severity=LogSeverity.ERROR,
                message="Unexpected outage during normal operation",
                phase=LogPhase.NORMAL,
            )
        ]
    )
    gen = _make_generator([draft])

    with pytest.raises(ValueError, match="forbidden severity"):
        generate_incident_logs_for_scenario(
            gen, scenario=scenario, window=window, stack=stack
        )


def test_generate_incident_logs_batch_skips_unapproved_scenarios(
    tmp_path: Path, stack: StackContext
):
    scenarios_dir = tmp_path / "scenarios"
    out_dir = tmp_path / "incident_logs"
    sched_path = tmp_path / "schedule.json"

    approved = _make_scenario("scn-001", review_status=ReviewStatus.APPROVED)
    pending = _make_scenario("scn-002", review_status=ReviewStatus.PENDING)
    save_scenario(approved, scenarios_dir)
    save_scenario(pending, scenarios_dir)

    gen = MagicMock()
    gen.get_model_name.return_value = "gemini-2.5-flash"

    def _fake_structured(context, schema, *, temperature=None):
        # Parse window_start from prompt so generated timestamp is always inside window
        for line in context.user_prompt.splitlines():
            if line.startswith("- window_start: "):
                ws = datetime.fromisoformat(line.split(": ", 1)[1].strip())
                return IncidentLogBatchDraft(
                    logs=[
                        IncidentLogDraft(
                            timestamp=ws + timedelta(minutes=5),
                            service="orders-svc",
                            severity=LogSeverity.ERROR,
                            message="Pool exhausted while acquiring DB connection",
                            phase=LogPhase.ERROR,
                        )
                    ]
                )
        raise AssertionError("window_start missing from prompt")

    gen.generate_structured.side_effect = _fake_structured

    saved = generate_incident_logs_batch(
        gen,
        stack=stack,
        scenarios_dir=scenarios_dir,
        output_dir=out_dir,
        schedule_path=sched_path,
    )

    assert [p.name for p in saved] == ["scn-001.json"]
    sched = load_schedule(sched_path)
    assert list(sched.windows.keys()) == ["scn-001"]
    loaded = load_incident_logs(saved[0])
    assert loaded.scenario_id == "scn-001"
    assert len(loaded.records) == 1


def test_cli_stage2_help():
    runner = CliRunner()
    res_gen = runner.invoke(root_app, ["eval", "generate", "incident-logs", "--help"])
    assert res_gen.exit_code == 0
    assert "--schedule" in res_gen.output
    assert "--cooldown-minutes" in res_gen.output

    res_rev = runner.invoke(root_app, ["eval", "review", "incident-logs", "--help"])
    assert res_rev.exit_code == 0
    assert "--status" in res_rev.output
    assert "--id" in res_rev.output
