from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from ragdologist.evaluation.benchmark_gen.io import (
    BenchmarkIOError,
    format_scenario_id,
    load_all_scenarios,
    load_scenario,
    load_stack_context,
    next_scenario_number,
    save_scenario,
)
from ragdologist.cli import app as root_app
from ragdologist.evaluation.benchmark_gen.models import (
    ReviewStatus,
    Scenario,
    ScenarioCategory,
    ScenarioComplexity,
    ScenarioDraft,
    StackContext,
)
from ragdologist.evaluation.benchmark_gen.prompts.scenario_prompts import PROMPT_VERSION
from ragdologist.evaluation.benchmark_gen.stages.generate_scenarios import (
    DEFAULT_STACK_PATH,
    generate_scenario,
    generate_scenarios,
)


@pytest.fixture
def stack() -> StackContext:
    return load_stack_context(DEFAULT_STACK_PATH)


def _make_draft(**overrides) -> ScenarioDraft:
    payload = {
        "title": "Database connection pool exhaustion during flash sale",
        "description": "High checkout concurrency exhausted the orders-svc connection pool against inventory-db.",
        "category": ScenarioCategory.MULTI_SERVICE_FAILURE,
        "complexity": ScenarioComplexity.MODERATE,
        "environment": "prod",
        "services": ["orders-svc", "inventory-db"],
        "incident_context": "Traffic spiked 4x after a marketing push; DB max_connections was reached.",
        "expected_behavior": "Checkout requests time out with HTTP 503 until pool pressure subsides.",
        "temporal_pattern": "Gradual saturation over 3 minutes, sustained errors for 5 minutes, recovery.",
        "has_recovery": True,
        "is_incident": True,
    }
    payload.update(overrides)
    return ScenarioDraft(**payload)


def _make_generator(drafts: list[ScenarioDraft], model_name: str = "gemini-2.5-flash") -> MagicMock:
    gen = MagicMock()
    gen.get_model_name.return_value = model_name
    gen.generate_structured.side_effect = drafts
    return gen


def test_default_stack_context_loads(stack: StackContext):
    assert stack.name == "acme-commerce"
    assert len(stack.services) == 12
    assert "orders-svc" in stack.service_names
    assert "inventory-db" in stack.service_names


def test_format_scenario_id():
    assert format_scenario_id(1) == "scn-001"
    assert format_scenario_id(42) == "scn-042"
    assert format_scenario_id(1000) == "scn-1000"
    with pytest.raises(ValueError):
        format_scenario_id(0)


def test_generate_scenario_attaches_metadata_and_pending_status(stack: StackContext):
    draft = _make_draft()
    gen = _make_generator([draft], model_name="gemini-2.5-flash")

    scenario = generate_scenario(
        gen,
        stack=stack,
        scenario_id="scn-001",
        category=ScenarioCategory.MULTI_SERVICE_FAILURE,
        complexity=ScenarioComplexity.MODERATE,
        environment="prod",
        temperature=0.2,
    )

    assert isinstance(scenario, Scenario)
    assert scenario.scenario_id == "scn-001"
    assert scenario.review_status == ReviewStatus.PENDING
    assert scenario.generation_metadata.model == "gemini-2.5-flash"
    assert scenario.generation_metadata.prompt_version == PROMPT_VERSION
    assert scenario.generation_metadata.temperature == 0.2
    assert scenario.generation_metadata.stack_name == stack.name
    assert scenario.generation_metadata.stack_version == stack.version
    assert scenario.title == draft.title
    assert gen.generate_structured.call_args.kwargs["temperature"] == 0.2


def test_generate_scenario_rejects_unknown_service(stack: StackContext):
    bad_draft = _make_draft(services=["orders-svc", "nonexistent-svc"])
    gen = _make_generator([bad_draft])

    with pytest.raises(ValueError, match="nonexistent-svc"):
        generate_scenario(
            gen,
            stack=stack,
            scenario_id="scn-001",
            category=ScenarioCategory.MULTI_SERVICE_FAILURE,
            complexity=ScenarioComplexity.MODERATE,
            environment="prod",
        )


def test_generate_scenario_rejects_inconsistent_normal_operation(stack: StackContext):
    bad_draft = _make_draft(
        category=ScenarioCategory.NORMAL_OPERATION,
        is_incident=True,
    )
    gen = _make_generator([bad_draft])

    with pytest.raises(ValueError, match="normal_operation"):
        generate_scenario(
            gen,
            stack=stack,
            scenario_id="scn-001",
            category=ScenarioCategory.NORMAL_OPERATION,
            complexity=ScenarioComplexity.SIMPLE,
            environment="prod",
        )


def test_generate_scenario_rejects_normal_operation_with_recovery(stack: StackContext):
    bad_draft = _make_draft(
        category=ScenarioCategory.NORMAL_OPERATION,
        is_incident=False,
        has_recovery=True,
    )
    gen = _make_generator([bad_draft])

    with pytest.raises(ValueError, match="has_recovery=False"):
        generate_scenario(
            gen,
            stack=stack,
            scenario_id="scn-001",
            category=ScenarioCategory.NORMAL_OPERATION,
            complexity=ScenarioComplexity.SIMPLE,
            environment="prod",
        )


def test_generate_scenario_rejects_single_service_multi_failure(stack: StackContext):
    bad_draft = _make_draft(
        category=ScenarioCategory.MULTI_SERVICE_FAILURE,
        services=["orders-svc"],
        is_incident=True,
    )
    gen = _make_generator([bad_draft])

    with pytest.raises(ValueError, match="at least 2 services"):
        generate_scenario(
            gen,
            stack=stack,
            scenario_id="scn-001",
            category=ScenarioCategory.MULTI_SERVICE_FAILURE,
            complexity=ScenarioComplexity.MODERATE,
            environment="prod",
        )


def test_generate_scenarios_persists_sequential_files_and_continues_numbering(
    tmp_path: Path, stack: StackContext
):
    draft_1 = _make_draft(
        title="Redis cache miss storm in catalog",
        category=ScenarioCategory.SERVICE_DEGRADATION,
        services=["catalog-svc"],
    )
    draft_2 = _make_draft(
        title="Routine TLS certificate rotation completed",
        category=ScenarioCategory.NORMAL_OPERATION,
        services=["api-gateway"],
        is_incident=False,
        has_recovery=False,
    )
    gen_1 = _make_generator([draft_1, draft_2])

    saved_1 = generate_scenarios(
        gen_1,
        stack=stack,
        count=2,
        output_dir=tmp_path,
        categories=[ScenarioCategory.SERVICE_DEGRADATION, ScenarioCategory.NORMAL_OPERATION],
        complexities=[ScenarioComplexity.SIMPLE],
        environments=["prod"],
        temperature=0.2,
    )

    assert [p.name for p in saved_1] == ["scn-001.json", "scn-002.json"]
    assert next_scenario_number(tmp_path) == 3

    loaded = load_scenario(saved_1[0])
    assert loaded.scenario_id == "scn-001"
    assert loaded.review_status == ReviewStatus.PENDING

    draft_3 = _make_draft(
        title="Missing JWT signing secret after deploy",
        category=ScenarioCategory.CONFIGURATION_ISSUE,
        services=["auth-api"],
    )
    gen_2 = _make_generator([draft_3])

    saved_2 = generate_scenarios(
        gen_2,
        stack=stack,
        count=1,
        output_dir=tmp_path,
        categories=[ScenarioCategory.CONFIGURATION_ISSUE],
        complexities=[ScenarioComplexity.MODERATE],
        environments=["staging"],
    )

    assert [p.name for p in saved_2] == ["scn-003.json"]
    all_scenarios = load_all_scenarios(tmp_path)
    assert [s.scenario_id for s in all_scenarios] == ["scn-001", "scn-002", "scn-003"]


def test_save_scenario_refuses_overwrite_by_default(tmp_path: Path, stack: StackContext):
    draft = _make_draft()
    gen = _make_generator([draft])
    scenario = generate_scenario(
        gen,
        stack=stack,
        scenario_id="scn-001",
        category=ScenarioCategory.MULTI_SERVICE_FAILURE,
        complexity=ScenarioComplexity.MODERATE,
        environment="prod",
    )

    save_scenario(scenario, tmp_path)
    with pytest.raises(BenchmarkIOError, match="already exists"):
        save_scenario(scenario, tmp_path)


def test_cli_generate_scenarios_help():
    runner = CliRunner()
    result = runner.invoke(root_app, ["eval", "generate", "scenarios", "--help"])
    assert result.exit_code == 0
    assert "--count" in result.output
    assert "--stack" in result.output
    assert "--category" in result.output
