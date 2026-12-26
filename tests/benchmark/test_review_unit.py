import json
from pathlib import Path

from typer.testing import CliRunner

from ragdologist.cli import app as root_app
from ragdologist.evaluation.benchmark_gen.io import (
    load_scenario,
    load_stack_context,
    save_scenario,
)
from ragdologist.evaluation.benchmark_gen.models import (
    GenerationMetadata,
    ReviewStatus,
    Scenario,
    ScenarioCategory,
    ScenarioComplexity,
    ScenarioDraft,
)
from ragdologist.evaluation.benchmark_gen.review import (
    render_scenario,
    run_review_loop,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_scenarios import (
    DEFAULT_STACK_PATH,
    _validate_draft_consistency,
)


def _make_scenario(scenario_id: str, **overrides) -> Scenario:
    payload = {
        "scenario_id": scenario_id,
        "title": f"Scenario {scenario_id} title",
        "description": "Orders service failed to acquire connections from inventory-db during peak load.",
        "category": ScenarioCategory.MULTI_SERVICE_FAILURE,
        "complexity": ScenarioComplexity.MODERATE,
        "environment": "prod",
        "services": ["orders-svc", "inventory-db"],
        "incident_context": "Traffic spiked 3x and exhausted the database connection pool.",
        "expected_behavior": "Checkout requests return HTTP 503 until concurrency drops.",
        "temporal_pattern": "Spike, 4 minutes of errors, gradual recovery.",
        "has_recovery": True,
        "is_incident": True,
        "review_status": ReviewStatus.PENDING,
        "generation_metadata": GenerationMetadata(
            model="gemini-2.5-flash",
            prompt_version="v1.1",
            temperature=0.2,
            stack_name="acme-commerce",
            stack_version="1.0",
        ),
    }
    payload.update(overrides)
    return Scenario(**payload)


def _update_review(item: Scenario, status: ReviewStatus, notes: str | None) -> Scenario:
    return item.model_copy(
        update={
            "review_status": status,
            "review_notes": notes if notes is not None else item.review_notes,
        }
    )


def test_review_loop_approve_reject_skip(tmp_path: Path):
    s1 = _make_scenario("scn-001")
    s2 = _make_scenario("scn-002")
    s3 = _make_scenario("scn-003")
    for s in (s1, s2, s3):
        save_scenario(s, tmp_path)

    inputs = iter(["a", "r", "unrealistic root cause", "s"])
    stats = run_review_loop(
        [s1, s2, s3],
        get_id=lambda s: s.scenario_id,
        get_status=lambda s: s.review_status,
        update_review=_update_review,
        render=render_scenario,
        save=lambda s: save_scenario(s, tmp_path, overwrite=True),
        prompt_fn=lambda _: next(inputs),
        echo_fn=lambda _: None,
    )

    assert stats.approved == 1
    assert stats.rejected == 1
    assert stats.skipped == 1
    assert load_scenario(tmp_path / "scn-001.json").review_status == ReviewStatus.APPROVED
    rejected = load_scenario(tmp_path / "scn-002.json")
    assert rejected.review_status == ReviewStatus.REJECTED
    assert rejected.review_notes == "unrealistic root cause"
    assert load_scenario(tmp_path / "scn-003.json").review_status == ReviewStatus.SKIPPED


def test_review_loop_edit_validates_and_retries(tmp_path: Path):
    s1 = _make_scenario("scn-001")
    save_scenario(s1, tmp_path)
    stack = load_stack_context(DEFAULT_STACK_PATH)

    bad_payload = s1.model_dump(mode="json")
    bad_payload["services"] = ["orders-svc", "ghost-svc"]

    good_payload = s1.model_dump(mode="json")
    good_payload["title"] = "Updated checkout pool exhaustion"

    edits = iter([json.dumps(bad_payload), json.dumps(good_payload)])
    inputs = iter(["e", "e", "a"])
    messages: list[str] = []

    def _validate(item: Scenario) -> None:
        _validate_draft_consistency(ScenarioDraft.model_validate(item.model_dump()), stack)

    stats = run_review_loop(
        [s1],
        get_id=lambda s: s.scenario_id,
        get_status=lambda s: s.review_status,
        update_review=_update_review,
        render=render_scenario,
        save=lambda s: save_scenario(s, tmp_path, overwrite=True),
        validate=_validate,
        prompt_fn=lambda _: next(inputs),
        echo_fn=messages.append,
        edit_fn=lambda _: next(edits),
    )

    assert stats.edited == 1
    assert stats.approved == 1
    assert any("ghost-svc" in m for m in messages)
    loaded = load_scenario(tmp_path / "scn-001.json")
    assert loaded.title == "Updated checkout pool exhaustion"
    assert loaded.review_status == ReviewStatus.APPROVED


def test_review_loop_filters_by_status_and_id(tmp_path: Path):
    s1 = _make_scenario("scn-001", review_status=ReviewStatus.APPROVED)
    s2 = _make_scenario("scn-002", review_status=ReviewStatus.PENDING)
    s3 = _make_scenario("scn-003", review_status=ReviewStatus.PENDING)
    for s in (s1, s2, s3):
        save_scenario(s, tmp_path)

    inputs = iter(["a"])
    stats = run_review_loop(
        [s1, s2, s3],
        get_id=lambda s: s.scenario_id,
        get_status=lambda s: s.review_status,
        update_review=_update_review,
        render=render_scenario,
        save=lambda s: save_scenario(s, tmp_path, overwrite=True),
        status_filter=ReviewStatus.PENDING,
        target_id="scn-003",
        prompt_fn=lambda _: next(inputs),
        echo_fn=lambda _: None,
    )

    assert stats.approved == 1
    assert load_scenario(tmp_path / "scn-002.json").review_status == ReviewStatus.PENDING
    assert load_scenario(tmp_path / "scn-003.json").review_status == ReviewStatus.APPROVED


def test_cli_review_scenarios_help():
    runner = CliRunner()
    result = runner.invoke(root_app, ["eval", "review", "scenarios", "--help"])
    assert result.exit_code == 0
    assert "--dir" in result.output
    assert "--status" in result.output
    assert "--id" in result.output
