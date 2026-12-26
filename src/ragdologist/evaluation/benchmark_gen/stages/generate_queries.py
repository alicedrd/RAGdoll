import logging
from pathlib import Path
from typing import Annotated

import typer

from ragdologist.core.config import get_settings
from ragdologist.evaluation.benchmark_gen.io import (
    format_query_id,
    load_all_incident_logs,
    load_all_scenarios,
    next_query_number,
    queries_path,
    save_queries,
)
from ragdologist.evaluation.benchmark_gen.models import (
    GenerationMetadata,
    GoldenQueryBatchDraft,
    GoldenQueryRecord,
    QueryCategory,
    RetrievalTag,
    ReviewStatus,
    Scenario,
    ScenarioGoldenQueries,
    ScenarioIncidentLogs,
)
from ragdologist.evaluation.benchmark_gen.prompts.query_prompts import (
    PROMPT_VERSION,
    build_queries_context,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_incident_logs import (
    DEFAULT_INCIDENT_LOGS_DIR,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_scenarios import (
    DEFAULT_SCENARIOS_DIR,
)
from ragdologist.evaluation.progress import configure_rich_logging, make_progress
from ragdologist.services.generator_llm import BaseGenerator, get_generator

logger = logging.getLogger(__name__)

DEFAULT_QUERIES_DIR = Path("evaluation/benchmark/data/queries")
DEFAULT_QUERY_TEMPERATURE = 0.7
DEFAULT_PER_SCENARIO = 3


def validate_queries_draft(
    draft: GoldenQueryBatchDraft,
    scenario: Scenario,
    incident_logs: ScenarioIncidentLogs,
) -> None:
    """Validate LLM-proposed golden queries for internal consistency."""
    seen_questions: set[str] = set()
    for idx, q in enumerate(draft.queries, start=1):
        norm = " ".join(q.question.lower().split())
        if norm in seen_questions:
            raise ValueError(
                f"Duplicate question in {scenario.scenario_id} (item #{idx}): {q.question!r}"
            )
        seen_questions.add(norm)

        if q.category == QueryCategory.MULTI_HOP and len(incident_logs.records) < 2:
            raise ValueError(
                f"Query #{idx} in {scenario.scenario_id} is multi_hop but scenario has < 2 log records"
            )
        if q.category == QueryCategory.RECOVERY and not scenario.has_recovery:
            raise ValueError(
                f"Query #{idx} in {scenario.scenario_id} asks about recovery, "
                f"but has_recovery=False"
            )
        if (
            q.category == QueryCategory.INSUFFICIENT_EVIDENCE
            and RetrievalTag.INSUFFICIENT_EVIDENCE not in q.tags
        ):
            raise ValueError(
                f"Query #{idx} in {scenario.scenario_id} has category 'insufficient_evidence' "
                f"but missing 'insufficient_evidence' tag"
            )
        if q.category == QueryCategory.MULTI_HOP and RetrievalTag.MULTI_HOP not in q.tags:
            raise ValueError(
                f"Query #{idx} in {scenario.scenario_id} has category 'multi_hop' "
                f"but missing 'multi_hop' tag"
            )


def generate_queries_for_scenario(
    generator: BaseGenerator,
    *,
    scenario: Scenario,
    incident_logs: ScenarioIncidentLogs,
    start_query_num: int,
    per_scenario: int = DEFAULT_PER_SCENARIO,
    temperature: float | None = DEFAULT_QUERY_TEMPERATURE,
) -> ScenarioGoldenQueries:
    """Generate, validate, and assign sequential query_ids for one approved scenario."""
    if per_scenario < 1:
        raise ValueError(f"per_scenario must be >= 1, got {per_scenario}")

    context = build_queries_context(
        scenario=scenario,
        incident_logs=incident_logs,
        per_scenario=per_scenario,
    )
    draft = generator.generate_structured(
        context,
        GoldenQueryBatchDraft,
        temperature=temperature,
    )
    validate_queries_draft(draft, scenario, incident_logs)

    records: list[GoldenQueryRecord] = []
    for offset, q in enumerate(draft.queries):
        # Deduplicate tags while preserving order
        unique_tags = list(dict.fromkeys(q.tags))
        records.append(
            GoldenQueryRecord(
                query_id=format_query_id(start_query_num + offset),
                scenario_id=scenario.scenario_id,
                question=q.question.strip(),
                category=q.category,
                difficulty=q.difficulty,
                tags=unique_tags,
            )
        )

    metadata = GenerationMetadata(
        model=generator.get_model_name(),
        prompt_version=PROMPT_VERSION,
        temperature=temperature,
        stack_name=scenario.generation_metadata.stack_name,
        stack_version=scenario.generation_metadata.stack_version,
    )
    return ScenarioGoldenQueries(
        scenario_id=scenario.scenario_id,
        review_status=ReviewStatus.PENDING,
        generation_metadata=metadata,
        queries=records,
    )


def generate_queries_batch(
    generator: BaseGenerator,
    *,
    scenarios_dir: Path = DEFAULT_SCENARIOS_DIR,
    incident_logs_dir: Path = DEFAULT_INCIDENT_LOGS_DIR,
    output_dir: Path = DEFAULT_QUERIES_DIR,
    target_id: str | None = None,
    count: int | None = None,
    per_scenario: int = DEFAULT_PER_SCENARIO,
    temperature: float | None = DEFAULT_QUERY_TEMPERATURE,
    overwrite: bool = False,
    show_progress: bool = False,
) -> list[Path]:
    """Generate golden queries for approved scenarios with approved incident logs."""
    approved_scenarios = {
        s.scenario_id: s
        for s in load_all_scenarios(scenarios_dir)
        if s.review_status == ReviewStatus.APPROVED
    }
    approved_logs = {
        item.scenario_id: item
        for item in load_all_incident_logs(incident_logs_dir)
        if item.review_status == ReviewStatus.APPROVED
    }

    eligible_ids = sorted(set(approved_scenarios) & set(approved_logs))
    candidates = [
        sid
        for sid in eligible_ids
        if (target_id is None or sid == target_id)
        and (overwrite or not queries_path(output_dir, sid).exists())
    ]
    if count is not None:
        candidates = candidates[:count]

    next_num = next_query_number(output_dir)
    saved_paths: list[Path] = []
    progress = make_progress() if (show_progress and candidates) else None
    if progress is not None:
        progress.start()
        task_id = progress.add_task("Generating queries", total=len(candidates))
    try:
        for sid in candidates:
            logger.info("Generating %d golden queries for %s", per_scenario, sid)
            result = generate_queries_for_scenario(
                generator,
                scenario=approved_scenarios[sid],
                incident_logs=approved_logs[sid],
                start_query_num=next_num,
                per_scenario=per_scenario,
                temperature=temperature,
            )
            next_num += len(result.queries)
            path = save_queries(result, output_dir, overwrite=overwrite)
            saved_paths.append(path)
            logger.info("Saved %d queries for %s -> %s", len(result.queries), sid, path)
            if progress is not None:
                progress.update(task_id, advance=1, description=f"Queries ({sid})")
    finally:
        if progress is not None:
            progress.stop()
    return saved_paths


def run(
    scenarios_dir: Annotated[
        Path,
        typer.Option("--scenarios-dir", help="Directory containing Stage 1 scenario JSON files."),
    ] = DEFAULT_SCENARIOS_DIR,
    incident_logs_dir: Annotated[
        Path,
        typer.Option("--incident-logs-dir", help="Directory containing Stage 2 incident log JSON files."),
    ] = DEFAULT_INCIDENT_LOGS_DIR,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory for Stage 4 golden query JSON files."),
    ] = DEFAULT_QUERIES_DIR,
    scenario_id: Annotated[
        str | None,
        typer.Option("--id", help="Generate queries for a single approved scenario ID (e.g., scn-001)."),
    ] = None,
    count: Annotated[
        int | None,
        typer.Option("--count", "-n", min=1, help="Max number of eligible scenarios to process."),
    ] = None,
    per_scenario: Annotated[
        int,
        typer.Option("--per-scenario", min=1, help="Number of questions to generate per scenario."),
    ] = DEFAULT_PER_SCENARIO,
    temperature: Annotated[
        float,
        typer.Option("--temperature", "-t", min=0.0, max=2.0, help="Sampling temperature override for query generation."),
    ] = DEFAULT_QUERY_TEMPERATURE,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Regenerate and overwrite existing query files."),
    ] = False,
) -> None:
    """Stage 4: Generate diverse golden investigation queries from approved scenarios and logs."""
    configure_rich_logging()

    settings = get_settings()
    generator = get_generator(settings.rag_llm)

    saved = generate_queries_batch(
        generator,
        scenarios_dir=scenarios_dir,
        incident_logs_dir=incident_logs_dir,
        output_dir=output_dir,
        target_id=scenario_id,
        count=count,
        per_scenario=per_scenario,
        temperature=temperature,
        overwrite=overwrite,
        show_progress=True,
    )
    if not saved:
        typer.echo("No eligible approved scenario/log pairs found for query generation.")
        return

    typer.echo(f"Generated golden queries for {len(saved)} scenario(s):")
    for path in saved:
        typer.echo(f"  - {path}")
