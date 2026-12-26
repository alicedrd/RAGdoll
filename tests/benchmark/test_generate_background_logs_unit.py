from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragdologist.cli import app as root_app
from ragdologist.evaluation.benchmark_gen.io import load_stack_context
from ragdologist.evaluation.benchmark_gen.models import (
    BackgroundLogTemplate,
    BackgroundTemplateCatalog,
    ScenarioSchedule,
    ScenarioWindow,
    StackContext,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_background_logs import (
    DEFAULT_TEMPLATES_PATH,
    BackgroundGenerationError,
    generate_background_logs,
    load_background_templates,
    write_background_logs,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_scenarios import (
    DEFAULT_STACK_PATH,
)
from ragdologist.models.logs.log_event import LogSeverity


@pytest.fixture
def stack() -> StackContext:
    return load_stack_context(DEFAULT_STACK_PATH)


@pytest.fixture
def catalog() -> BackgroundTemplateCatalog:
    return load_background_templates(DEFAULT_TEMPLATES_PATH)


def test_default_background_templates_valid(catalog: BackgroundTemplateCatalog):
    assert len(catalog.templates) >= 15
    for tpl in catalog.templates:
        assert tpl.severity not in (LogSeverity.ERROR, LogSeverity.CRITICAL)


def test_generate_background_logs_reproducible_and_sorted(
    stack: StackContext, catalog: BackgroundTemplateCatalog
):
    sched = ScenarioSchedule(
        seed=42,
        timeline_start=datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC),
        timeline_end=datetime(2026, 12, 5, 0, 0, 0, tzinfo=UTC),
        cooldown_minutes=60,
        windows={},
    )
    recs_a, meta_a = generate_background_logs(
        catalog=catalog,
        stack=stack,
        schedule=sched,
        incident_scenario_ids=set(),
        reserved_ids=set(),
        count=40,
        seed=123,
    )
    recs_b, _ = generate_background_logs(
        catalog=catalog,
        stack=stack,
        schedule=sched,
        incident_scenario_ids=set(),
        reserved_ids=set(),
        count=40,
        seed=123,
    )

    assert meta_a.count == 40
    assert [r.model_dump() for r in recs_a] == [r.model_dump() for r in recs_b]
    timestamps = [r.event.timestamp for r in recs_a]
    assert timestamps == sorted(timestamps)


def test_contradiction_guard_excludes_incident_windows(stack: StackContext):
    # Tiny 3-hour timeline where orders-svc is in incident for the middle 2 hours
    t0 = datetime(2026, 12, 10, 10, 0, 0, tzinfo=UTC)
    t_end = t0 + timedelta(hours=3)
    inc_win = ScenarioWindow(
        scenario_id="scn-001",
        environment="prod",
        services=["orders-svc"],
        window_start=t0 + timedelta(minutes=30),
        window_end=t0 + timedelta(hours=2, minutes=30),
    )
    sched = ScenarioSchedule(
        seed=42,
        timeline_start=t0,
        timeline_end=t_end,
        cooldown_minutes=0,
        windows={"scn-001": inc_win},
    )
    narrow_catalog = BackgroundTemplateCatalog(
        version="test",
        templates=[
            BackgroundLogTemplate(
                template_id="hc",
                category="healthcheck",
                severity=LogSeverity.INFO,
                message="Healthcheck passed for {service}",
                services=["orders-svc"],
            )
        ],
    )
    # Use a prod-only stack so every event hits (prod, orders-svc)
    prod_stack = stack.model_copy(update={"environments": ["prod"]})

    records, meta = generate_background_logs(
        catalog=narrow_catalog,
        stack=prod_stack,
        schedule=sched,
        incident_scenario_ids={"scn-001"},
        reserved_ids={"bg-0001"},
        count=25,
        seed=9,
        buffer_minutes=5,
    )

    assert meta.excluded_incident_windows == 1
    assert all(r.record_id != "bg-0001" for r in records)
    buf = timedelta(minutes=5)
    for rec in records:
        ts = rec.event.timestamp
        assert ts < inc_win.window_start - buf or ts > inc_win.window_end + buf


def test_load_background_templates_rejects_error_severity(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text(
        '{"version":"1.0","templates":[{"template_id":"bad","category":"x","severity":"ERROR","message":"boom happened"}]}',
        encoding="utf-8",
    )
    with pytest.raises(BackgroundGenerationError, match="ERROR"):
        load_background_templates(bad)


def test_write_background_logs(
    tmp_path: Path, stack: StackContext, catalog: BackgroundTemplateCatalog
):
    sched = ScenarioSchedule(
        seed=42,
        timeline_start=datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC),
        timeline_end=datetime(2026, 12, 2, 0, 0, 0, tzinfo=UTC),
        cooldown_minutes=60,
        windows={},
    )
    records, meta = generate_background_logs(
        catalog=catalog,
        stack=stack,
        schedule=sched,
        incident_scenario_ids=set(),
        reserved_ids=set(),
        count=5,
        seed=1,
    )
    jsonl_path, meta_path = write_background_logs(records, meta, tmp_path)
    assert jsonl_path.is_file()
    assert meta_path.is_file()
    assert len(jsonl_path.read_text(encoding="utf-8").splitlines()) == 5


def test_cli_background_logs_help():
    runner = CliRunner()
    res = runner.invoke(root_app, ["eval", "generate", "background-logs", "--help"])
    assert res.exit_code == 0
    assert "--count" in res.output
    assert "--seed" in res.output
    assert "--templates" in res.output
