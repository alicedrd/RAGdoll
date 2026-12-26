import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from evaluation.benchmark.io import (
    format_scenario_id,
    load_all_scenarios,
    next_scenario_number,
    save_scenario,
)
from evaluation.benchmark.models import (
    GenerationMetadata,
    ReviewStatus,
    Scenario,
    ScenarioCategory,
    ScenarioComplexity,
    ScenarioDraft,
)
from evaluation.benchmark.prompts.scenario_prompts import (
    PROMPT_VERSION,
    build_scenario_context,
)
from ragdologist.core.config import get_settings
from ragdologist.services.generator_llm import BaseGenerator, get_generator

logger = logging.getLogger(__name__)

DEFAULT_SCENARIOS_DIR = Path("evaluation/benchmark/data/scenarios")
DEFAULT_ENVIRONMENTS: tuple[str, ...] = ("prod", "prod", "staging", "dev")
DEFAULT_CATEGORIES: tuple[ScenarioCategory, ...] = tuple(ScenarioCategory)
DEFAULT_COMPLEXITIES: tuple[ScenarioComplexity, ...] = tuple(ScenarioComplexity)


def _validate_draft_consistency(draft: ScenarioDraft) -> None:
    """Apply lightweight deterministic consistency checks to an LLM scenario draft."""
    if draft.category == ScenarioCategory.NORMAL_OPERATION and draft.is_incident:
        raise ValueError(
            "Scenario with category 'normal_operation' must have is_incident=False"
        )
    if draft.category != ScenarioCategory.NORMAL_OPERATION and not draft.is_incident:
        raise ValueError(
            f"Scenario with category '{draft.category.value}' must have is_incident=True"
        )
    if draft.category == ScenarioCategory.MULTI_SERVICE_FAILURE and len(draft.services) < 2:
        raise ValueError(
            "Scenario with category 'multi_service_failure' must involve at least 2 services"
        )


def generate_scenario(
    generator: BaseGenerator,
    *,
    scenario_id: str,
    category: ScenarioCategory,
    complexity: ScenarioComplexity,
    environment: str,
    existing_titles: list[str] | None = None,
    temperature: float | None = None,
) -> Scenario:
    """Generate and validate a single Stage 1 scenario using the configured BaseGenerator."""
    context = build_scenario_context(
        category=category,
        complexity=complexity,
        environment=environment,
        existing_titles=existing_titles,
    )
    draft = generator.generate_structured(context, ScenarioDraft)
    _validate_draft_consistency(draft)

    metadata = GenerationMetadata(
        model=generator.get_model_name(),
        prompt_version=PROMPT_VERSION,
        temperature=temperature,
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
    count: int,
    output_dir: Path = DEFAULT_SCENARIOS_DIR,
    categories: Sequence[ScenarioCategory] = DEFAULT_CATEGORIES,
    complexities: Sequence[ScenarioComplexity] = DEFAULT_COMPLEXITIES,
    environments: Sequence[str] = DEFAULT_ENVIRONMENTS,
    temperature: float | None = None,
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

    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1: Generate structured synthetic benchmark scenarios via LLM."
    )
    parser.add_argument(
        "--count",
        type=int,
        default=5,
        help="Number of scenarios to generate (default: 5).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_SCENARIOS_DIR,
        help=f"Directory for scenario JSON files (default: {DEFAULT_SCENARIOS_DIR}).",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=[c.value for c in ScenarioCategory],
        default=None,
        help="Optional subset of scenario categories to cycle through.",
    )
    parser.add_argument(
        "--complexities",
        nargs="+",
        choices=[c.value for c in ScenarioComplexity],
        default=None,
        help="Optional subset of complexity levels to cycle through.",
    )
    parser.add_argument(
        "--environments",
        nargs="+",
        default=None,
        help="Optional list of environments to cycle through.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    settings = get_settings()
    llm_config = settings.rag_llm
    generator = get_generator(llm_config)

    categories = (
        [ScenarioCategory(c) for c in args.categories]
        if args.categories
        else DEFAULT_CATEGORIES
    )
    complexities = (
        [ScenarioComplexity(c) for c in args.complexities]
        if args.complexities
        else DEFAULT_COMPLEXITIES
    )
    environments = args.environments if args.environments else DEFAULT_ENVIRONMENTS

    saved = generate_scenarios(
        generator,
        count=args.count,
        output_dir=args.output_dir,
        categories=categories,
        complexities=complexities,
        environments=environments,
        temperature=llm_config.temperature,
    )
    print(f"Generated {len(saved)} scenario(s):")
    for path in saved:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
