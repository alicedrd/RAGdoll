import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer

from ragdologist.evaluation.benchmark_gen.io import (
    format_scenario_id,
    load_all_scenarios,
    load_stack_context,
    next_scenario_number,
    save_scenario,
)
from ragdologist.evaluation.benchmark_gen.models import (
    GenerationMetadata,
    ReviewStatus,
    Scenario,
    ScenarioCategory,
    ScenarioComplexity,
    ScenarioDraft,
    StackContext,
)
from ragdologist.evaluation.benchmark_gen.prompts.scenario_prompts import (
    PROMPT_VERSION,
    build_scenario_context,
)
from ragdologist.core.config import get_settings
from ragdologist.evaluation.progress import configure_rich_logging, make_progress
from ragdologist.services.generator_llm import BaseGenerator, get_generator

logger = logging.getLogger(__name__)

DEFAULT_SCENARIOS_DIR = Path("evaluation/benchmark/data/scenarios")
DEFAULT_STACK_PATH = Path("evaluation/benchmark/config/stack_context.json")
DEFAULT_SCENARIO_TEMPERATURE = 0.8
DEFAULT_ENVIRONMENTS: tuple[str, ...] = ("prod", "prod", "staging", "dev")
DEFAULT_CATEGORIES: tuple[ScenarioCategory, ...] = tuple(ScenarioCategory)
DEFAULT_COMPLEXITIES: tuple[ScenarioComplexity, ...] = tuple(ScenarioComplexity)


def _validate_draft_consistency(draft: ScenarioDraft, stack: StackContext) -> None:
    """Apply lightweight deterministic consistency checks to an LLM scenario draft."""
    if draft.category == ScenarioCategory.NORMAL_OPERATION and draft.is_incident:
        raise ValueError(
            "Scenario with category 'normal_operation' must have is_incident=False"
        )
    if draft.category == ScenarioCategory.NORMAL_OPERATION and draft.has_recovery:
        raise ValueError(
            "Scenario with category 'normal_operation' must have has_recovery=False"
        )
    if draft.category != ScenarioCategory.NORMAL_OPERATION and not draft.is_incident:
        raise ValueError(
            f"Scenario with category '{draft.category.value}' must have is_incident=True"
        )
    if draft.category == ScenarioCategory.MULTI_SERVICE_FAILURE and len(draft.services) < 2:
        raise ValueError(
            "Scenario with category 'multi_service_failure' must involve at least 2 services"
        )
    unknown_services = sorted(set(draft.services) - stack.service_names)
    if unknown_services:
        raise ValueError(
            f"Scenario references unknown service(s) not in stack '{stack.name}': "
            f"{', '.join(unknown_services)}"
        )


def generate_scenario(
    generator: BaseGenerator,
    *,
    stack: StackContext,
    scenario_id: str,
    category: ScenarioCategory,
    complexity: ScenarioComplexity,
    environment: str,
    existing_titles: list[str] | None = None,
    temperature: float | None = None,
) -> Scenario:
    """Generate and validate a single Stage 1 scenario using the configured BaseGenerator."""
    context = build_scenario_context(
        stack=stack,
        category=category,
        complexity=complexity,
        environment=environment,
        existing_titles=existing_titles,
    )
    draft = generator.generate_structured(
        context,
        ScenarioDraft,
        temperature=temperature,
    )
    _validate_draft_consistency(draft, stack)

    metadata = GenerationMetadata(
        model=generator.get_model_name(),
        prompt_version=PROMPT_VERSION,
        temperature=temperature,
        stack_name=stack.name,
        stack_version=stack.version,
    )
    return Scenario(
        **draft.model_dump(),
        scenario_id=scenario_id,
        review_status=ReviewStatus.PENDING,
        generation_metadata=metadata,
    )


def generate_scenarios(
    generator: BaseGenerator,
    *,
    stack: StackContext,
    count: int,
    output_dir: Path = DEFAULT_SCENARIOS_DIR,
    categories: Sequence[ScenarioCategory] = DEFAULT_CATEGORIES,
    complexities: Sequence[ScenarioComplexity] = DEFAULT_COMPLEXITIES,
    environments: Sequence[str] = DEFAULT_ENVIRONMENTS,
    temperature: float | None = None,
    show_progress: bool = False,
) -> list[Path]:
    """Generate `count` scenarios, cycling through specs, and save one JSON file per scenario."""
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if not categories:
        raise ValueError("categories must not be empty")
    if not complexities:
        raise ValueError("complexities must not be empty")
    if not environments:
        raise ValueError("environments must not be empty")

    existing = load_all_scenarios(output_dir)
    existing_titles = [s.title for s in existing]
    next_num = next_scenario_number(output_dir)

    saved_paths: list[Path] = []
    progress = make_progress() if show_progress else None
    if progress is not None:
        progress.start()
        task_id = progress.add_task("Generating scenarios", total=count)
    try:
        for idx in range(count):
            scenario_id = format_scenario_id(next_num + idx)
            category = categories[idx % len(categories)]
            complexity = complexities[idx % len(complexities)]
            environment = environments[idx % len(environments)]

            logger.info(
                "Generating %s (category=%s, complexity=%s, environment=%s)",
                scenario_id,
                category.value,
                complexity.value,
                environment,
            )
            scenario = generate_scenario(
                generator,
                stack=stack,
                scenario_id=scenario_id,
                category=category,
                complexity=complexity,
                environment=environment,
                existing_titles=existing_titles,
                temperature=temperature,
            )
            path = save_scenario(scenario, output_dir)
            saved_paths.append(path)
            existing_titles.append(scenario.title)
            logger.info("Saved scenario %s -> %s", scenario_id, path)
            if progress is not None:
                progress.update(task_id, advance=1, description=f"Scenarios ({scenario_id})")
    finally:
        if progress is not None:
            progress.stop()

    return saved_paths


def run(
    count: Annotated[
        int,
        typer.Option("--count", "-n", min=1, help="Number of scenarios to generate."),
    ] = 5,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory for scenario JSON files."),
    ] = DEFAULT_SCENARIOS_DIR,
    stack_path: Annotated[
        Path,
        typer.Option("--stack", help="Path to shared stack context JSON."),
    ] = DEFAULT_STACK_PATH,
    categories: Annotated[
        list[ScenarioCategory] | None,
        typer.Option("--category", "-c", help="Scenario category to cycle through (repeatable)."),
    ] = None,
    complexities: Annotated[
        list[ScenarioComplexity] | None,
        typer.Option("--complexity", help="Scenario complexity level to cycle through (repeatable)."),
    ] = None,
    environments: Annotated[
        list[str] | None,
        typer.Option("--env", "-e", help="Environment to cycle through (repeatable)."),
    ] = None,
    temperature: Annotated[
        float,
        typer.Option(
            "--temperature",
            "-t",
            min=0.0,
            max=2.0,
            help="Sampling temperature override for creative scenario generation.",
        ),
    ] = DEFAULT_SCENARIO_TEMPERATURE,
) -> None:
    """Stage 1: Generate structured synthetic benchmark scenarios via LLM."""
    configure_rich_logging()

    settings = get_settings()
    llm_config = settings.rag_llm
    generator = get_generator(llm_config)
    stack = load_stack_context(stack_path)

    saved = generate_scenarios(
        generator,
        stack=stack,
        count=count,
        output_dir=output_dir,
        categories=categories if categories else DEFAULT_CATEGORIES,
        complexities=complexities if complexities else DEFAULT_COMPLEXITIES,
        environments=environments if environments else stack.environments,
        temperature=temperature,
        show_progress=True,
    )
    typer.echo(f"Generated {len(saved)} scenario(s):")
    for path in saved:
        typer.echo(f"  - {path}")


if __name__ == "__main__":
    typer.run(run)
