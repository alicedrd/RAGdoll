import logging
from datetime import UTC
from pathlib import Path
from typing import Annotated

import typer

from ragdologist.core.config import get_settings
from ragdologist.evaluation.benchmark_gen.io import (
    ground_truths_path,
    load_all_incident_logs,
    load_all_queries,
    load_all_scenarios,
    save_ground_truths,
)
from ragdologist.evaluation.benchmark_gen.models import (
    ExpectedConstraints,
    GenerationMetadata,
    GroundTruthBatchDraft,
    GroundTruthRecord,
    QueryCategory,
    ReviewStatus,
    Scenario,
    ScenarioGoldenQueries,
    ScenarioGroundTruths,
    ScenarioIncidentLogs,
)
from ragdologist.evaluation.benchmark_gen.prompts.ground_truth_prompts import (
    PROMPT_VERSION,
    build_ground_truths_context,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_incident_logs import (
    DEFAULT_INCIDENT_LOGS_DIR,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_queries import (
    DEFAULT_QUERIES_DIR,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_scenarios import (
    DEFAULT_SCENARIOS_DIR,
)
from ragdologist.evaluation.progress import configure_rich_logging, make_progress
from ragdologist.services.generator_llm import BaseGenerator, get_generator
from ragdologist.services.parser.logs.log_event_normalize import normalize_timestamp

logger = logging.getLogger(__name__)

DEFAULT_GROUND_TRUTHS_DIR = Path("evaluation/benchmark/data/ground_truths")
DEFAULT_GROUND_TRUTH_TEMPERATURE = 0.1


def validate_ground_truths_records(
    records: list[GroundTruthRecord],
    scenario: Scenario,
    incident_logs: ScenarioIncidentLogs,
    queries: ScenarioGoldenQueries,
) -> None:
    """Deterministically validate ground truth cross-references and constraints."""
    expected_qids = [q.query_id for q in queries.queries]
    queries_by_id = {q.query_id: q for q in queries.queries}
    valid_record_ids = {r.record_id for r in incident_logs.records}
    valid_services = set(scenario.services)

    actual_qids = [gt.query_id for gt in records]
    if len(actual_qids) != len(set(actual_qids)):
        raise ValueError(f"Duplicate query_id in ground truths for {scenario.scenario_id}")
    if set(actual_qids) != set(expected_qids):
        missing = sorted(set(expected_qids) - set(actual_qids))
        extra = sorted(set(actual_qids) - set(expected_qids))
        raise ValueError(
            f"Ground truth query_id mismatch for {scenario.scenario_id}: "
            f"missing={missing}, extra={extra}"
        )

    for gt in records:
        if len(gt.relevant_record_ids) != len(set(gt.relevant_record_ids)):
            raise ValueError(f"Duplicate relevant_record_ids in {gt.query_id}")
        unknown_rids = sorted(set(gt.relevant_record_ids) - valid_record_ids)
        if unknown_rids:
            raise ValueError(
                f"Query {gt.query_id} references unknown record_id(s): {', '.join(unknown_rids)}"
            )

        if len(gt.expected_affected_services) != len(set(gt.expected_affected_services)):
            raise ValueError(f"Duplicate expected_affected_services in {gt.query_id}")
        unknown_svcs = sorted(set(gt.expected_affected_services) - valid_services)
        if unknown_svcs:
            raise ValueError(
                f"Query {gt.query_id} references service(s) not in {scenario.scenario_id}: "
                f"{', '.join(unknown_svcs)}"
            )

        q = queries_by_id[gt.query_id]
        if (
            q.category == QueryCategory.INSUFFICIENT_EVIDENCE
            and not gt.expected_insufficient_evidence
        ):
            raise ValueError(
                f"Query {gt.query_id} has category 'insufficient_evidence' "
                f"but expected_insufficient_evidence=False"
            )
        if not gt.expected_insufficient_evidence and not gt.relevant_record_ids:
            raise ValueError(
                f"Answerable query {gt.query_id} must cite at least one relevant_record_id"
            )

        c = gt.expected_constraints
        if c.start_time and c.end_time:
            if normalize_timestamp(c.start_time) > normalize_timestamp(c.end_time):
                raise ValueError(f"Query {gt.query_id} has start_time after end_time")


def generate_ground_truths_for_scenario(
    generator: BaseGenerator,
    *,
    scenario: Scenario,
    incident_logs: ScenarioIncidentLogs,
    queries: ScenarioGoldenQueries,
    temperature: float | None = DEFAULT_GROUND_TRUTH_TEMPERATURE,
) -> ScenarioGroundTruths:
    """Propose and deterministically validate ground truths for one scenario."""
    context = build_ground_truths_context(
        scenario=scenario,
        incident_logs=incident_logs,
        queries=queries,
    )
    draft = generator.generate_structured(
        context,
        GroundTruthBatchDraft,
        temperature=temperature,
    )

    records: list[GroundTruthRecord] = []
    for item in draft.ground_truths:
        c = item.expected_constraints
        constraints = ExpectedConstraints(
            metadata_filters={m.key: m.value for m in c.metadata_filters},
            start_time=normalize_timestamp(c.start_time).astimezone(UTC)
            if c.start_time
            else None,
            end_time=normalize_timestamp(c.end_time).astimezone(UTC)
            if c.end_time
            else None,
        )
        records.append(
            GroundTruthRecord(
                query_id=item.query_id,
                scenario_id=scenario.scenario_id,
                relevant_record_ids=item.relevant_record_ids,
                expected_findings=[f.strip() for f in item.expected_findings if f.strip()],
                expected_affected_services=item.expected_affected_services,
                expected_constraints=constraints,
                expected_insufficient_evidence=item.expected_insufficient_evidence,
            )
        )

    validate_ground_truths_records(records, scenario, incident_logs, queries)

    order = {q.query_id: idx for idx, q in enumerate(queries.queries)}
    records.sort(key=lambda r: order[r.query_id])

    metadata = GenerationMetadata(
        model=generator.get_model_name(),
        prompt_version=PROMPT_VERSION,
        temperature=temperature,
        stack_name=scenario.generation_metadata.stack_name,
        stack_version=scenario.generation_metadata.stack_version,
    )
    return ScenarioGroundTruths(
        scenario_id=scenario.scenario_id,
        review_status=ReviewStatus.PENDING,
        generation_metadata=metadata,
        ground_truths=records,
    )


def generate_ground_truths_batch(
    generator: BaseGenerator,
    *,
    scenarios_dir: Path = DEFAULT_SCENARIOS_DIR,
    incident_logs_dir: Path = DEFAULT_INCIDENT_LOGS_DIR,
    queries_dir: Path = DEFAULT_QUERIES_DIR,
    output_dir: Path = DEFAULT_GROUND_TRUTHS_DIR,
    target_id: str | None = None,
    count: int | None = None,
    temperature: float | None = DEFAULT_GROUND_TRUTH_TEMPERATURE,
    overwrite: bool = False,
    show_progress: bool = False,
) -> list[Path]:
    """Generate ground truths for approved (scenario, incident_logs, queries) triples."""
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
    approved_queries = {
        item.scenario_id: item
        for item in load_all_queries(queries_dir)
        if item.review_status == ReviewStatus.APPROVED
    }

    eligible_ids = sorted(
        set(approved_scenarios) & set(approved_logs) & set(approved_queries)
    )
    candidates = [
        sid
        for sid in eligible_ids
        if (target_id is None or sid == target_id)
        and (overwrite or not ground_truths_path(output_dir, sid).exists())
    ]
    if count is not None:
        candidates = candidates[:count]

    saved_paths: list[Path] = []
    progress = make_progress() if (show_progress and candidates) else None
    if progress is not None:
        progress.start()
        task_id = progress.add_task("Generating ground truths", total=len(candidates))
    try:
        for sid in candidates:
            logger.info("Generating ground truths for %s", sid)
            result = generate_ground_truths_for_scenario(
                generator,
                scenario=approved_scenarios[sid],
                incident_logs=approved_logs[sid],
                queries=approved_queries[sid],
                temperature=temperature,
            )
            path = save_ground_truths(result, output_dir, overwrite=overwrite)
            saved_paths.append(path)
            logger.info(
                "Saved %d ground truth(s) for %s -> %s",
                len(result.ground_truths),
                sid,
                path,
            )
            if progress is not None:
                progress.update(
                    task_id, advance=1, description=f"Ground truths ({sid})"
                )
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
    queries_dir: Annotated[
        Path,
        typer.Option("--queries-dir", help="Directory containing Stage 4 query JSON files."),
    ] = DEFAULT_QUERIES_DIR,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory for Stage 5 ground truth JSON files."),
    ] = DEFAULT_GROUND_TRUTHS_DIR,
    scenario_id: Annotated[
        str | None,
        typer.Option("--id", help="Generate ground truths for a single scenario ID (e.g., scn-001)."),
    ] = None,
    count: Annotated[
        int | None,
        typer.Option("--count", "-n", min=1, help="Max number of eligible scenarios to process."),
    ] = None,
    temperature: Annotated[
        float,
        typer.Option("--temperature", "-t", min=0.0, max=2.0, help="Sampling temperature override for ground truth generation."),
    ] = DEFAULT_GROUND_TRUTH_TEMPERATURE,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Regenerate and overwrite existing ground truth files."),
    ] = False,
) -> None:
    """Stage 5: Propose and deterministically validate ground truths for approved queries."""
    configure_rich_logging()

    settings = get_settings()
    generator = get_generator(settings.rag_llm)

    saved = generate_ground_truths_batch(
        generator,
        scenarios_dir=scenarios_dir,
        incident_logs_dir=incident_logs_dir,
        queries_dir=queries_dir,
        output_dir=output_dir,
        target_id=scenario_id,
        count=count,
        temperature=temperature,
        overwrite=overwrite,
        show_progress=True,
    )
    if not saved:
        typer.echo("No eligible approved scenario/log/query triples found for ground truth generation.")
        return

    typer.echo(f"Generated ground truths for {len(saved)} scenario(s):")
    for path in saved:
        typer.echo(f"  - {path}")
