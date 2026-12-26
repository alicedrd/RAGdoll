import logging
from datetime import UTC
from pathlib import Path
from typing import Annotated

import typer

from ragdologist.core.config import get_settings
from ragdologist.evaluation.benchmark_gen.io import (
    format_incident_record_id,
    incident_logs_path,
    load_all_scenarios,
    load_schedule,
    load_stack_context,
    save_incident_logs,
    save_schedule,
)
from ragdologist.evaluation.benchmark_gen.models import (
    GenerationMetadata,
    IncidentLogBatchDraft,
    IncidentLogRecord,
    ReviewStatus,
    Scenario,
    ScenarioIncidentLogs,
    ScenarioWindow,
    StackContext,
)
from ragdologist.evaluation.benchmark_gen.prompts.log_prompts import (
    PROMPT_VERSION,
    build_incident_logs_context,
)
from ragdologist.evaluation.benchmark_gen.scheduler import (
    DEFAULT_COOLDOWN_MINUTES,
    DEFAULT_SEED,
    schedule_scenarios,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_scenarios import (
    DEFAULT_SCENARIOS_DIR,
    DEFAULT_STACK_PATH,
)
from ragdologist.evaluation.progress import configure_rich_logging, make_progress
from ragdologist.models.logs.log_event import LogEvent, LogSeverity
from ragdologist.services.generator_llm import BaseGenerator, get_generator
from ragdologist.services.parser.logs.log_event_normalize import normalize_timestamp

logger = logging.getLogger(__name__)

DEFAULT_INCIDENT_LOGS_DIR = Path("evaluation/benchmark/data/incident_logs")
DEFAULT_SCHEDULE_PATH = Path("evaluation/benchmark/data/schedule.json")
DEFAULT_LOG_TEMPERATURE = 0.4


def validate_incident_logs_draft(
    draft: IncidentLogBatchDraft,
    scenario: Scenario,
    window: ScenarioWindow,
) -> None:
    """Validate LLM-proposed incident logs against scenario rules and assigned window."""
    allowed_services = set(scenario.services)
    for idx, log in enumerate(draft.logs, start=1):
        ts = normalize_timestamp(log.timestamp)
        if ts < window.window_start or ts > window.window_end:
            raise ValueError(
                f"Log #{idx} timestamp {ts.isoformat()} falls outside window "
                f"[{window.window_start.isoformat()}, {window.window_end.isoformat()}] "
                f"for {scenario.scenario_id}"
            )
        if log.service not in allowed_services:
            raise ValueError(
                f"Log #{idx} references service '{log.service}' not in "
                f"{scenario.scenario_id}.services ({', '.join(sorted(allowed_services))})"
            )
        if not scenario.is_incident and log.severity in (
            LogSeverity.ERROR,
            LogSeverity.CRITICAL,
        ):
            raise ValueError(
                f"Normal-operation scenario {scenario.scenario_id} emitted "
                f"forbidden severity '{log.severity.value}' in log #{idx}"
            )


def generate_incident_logs_for_scenario(
    generator: BaseGenerator,
    *,
    scenario: Scenario,
    window: ScenarioWindow,
    stack: StackContext,
    temperature: float | None = DEFAULT_LOG_TEMPERATURE,
) -> ScenarioIncidentLogs:
    """Generate, validate, sort, and persist-ready wrap logs for one approved scenario."""
    context = build_incident_logs_context(
        scenario=scenario,
        window=window,
        stack=stack,
    )
    draft = generator.generate_structured(
        context,
        IncidentLogBatchDraft,
        temperature=temperature,
    )
    validate_incident_logs_draft(draft, scenario, window)

    sorted_logs = sorted(draft.logs, key=lambda entry: normalize_timestamp(entry.timestamp))
    records: list[IncidentLogRecord] = []
    for seq, entry in enumerate(sorted_logs, start=1):
        flat_meta = {m.key: m.value for m in entry.metadata}
        ts = normalize_timestamp(entry.timestamp).astimezone(UTC)
        event = LogEvent(
            timestamp=ts,
            service=entry.service,
            severity=entry.severity,
            message=entry.message,
            metadata=flat_meta,
        )
        records.append(
            IncidentLogRecord(
                record_id=format_incident_record_id(scenario.scenario_id, seq),
                scenario_id=scenario.scenario_id,
                environment=scenario.environment,
                phase=entry.phase,
                event=event,
            )
        )

    metadata = GenerationMetadata(
        model=generator.get_model_name(),
        prompt_version=PROMPT_VERSION,
        temperature=temperature,
        stack_name=stack.name,
        stack_version=stack.version,
    )
    return ScenarioIncidentLogs(
        scenario_id=scenario.scenario_id,
        environment=scenario.environment,
        window_start=window.window_start,
        window_end=window.window_end,
        review_status=ReviewStatus.PENDING,
        generation_metadata=metadata,
        records=records,
    )


def generate_incident_logs_batch(
    generator: BaseGenerator,
    *,
    stack: StackContext,
    scenarios_dir: Path = DEFAULT_SCENARIOS_DIR,
    output_dir: Path = DEFAULT_INCIDENT_LOGS_DIR,
    schedule_path: Path = DEFAULT_SCHEDULE_PATH,
    target_id: str | None = None,
    count: int | None = None,
    seed: int = DEFAULT_SEED,
    cooldown_minutes: int = DEFAULT_COOLDOWN_MINUTES,
    temperature: float | None = DEFAULT_LOG_TEMPERATURE,
    overwrite: bool = False,
    show_progress: bool = False,
) -> list[Path]:
    """Schedule approved scenarios and generate incident logs for eligible ones."""
    all_scenarios = load_all_scenarios(scenarios_dir)
    approved = [s for s in all_scenarios if s.review_status == ReviewStatus.APPROVED]
    if not approved:
        return []

    existing_schedule = load_schedule(schedule_path) if schedule_path.exists() else None
    schedule = schedule_scenarios(
        approved,
        existing_schedule=existing_schedule,
        seed=seed,
        cooldown_minutes=cooldown_minutes,
    )
    save_schedule(schedule, schedule_path)

    candidates = [
        s
        for s in approved
        if (target_id is None or s.scenario_id == target_id)
        and (overwrite or not incident_logs_path(output_dir, s.scenario_id).exists())
    ]
    if count is not None:
        candidates = candidates[:count]

    saved_paths: list[Path] = []
    progress = make_progress() if (show_progress and candidates) else None
    if progress is not None:
        progress.start()
        task_id = progress.add_task("Generating incident logs", total=len(candidates))
    try:
        for scenario in candidates:
            window = schedule.windows[scenario.scenario_id]
            logger.info(
                "Generating incident logs for %s in [%s, %s]",
                scenario.scenario_id,
                window.window_start.isoformat(),
                window.window_end.isoformat(),
            )
            incident_logs = generate_incident_logs_for_scenario(
                generator,
                scenario=scenario,
                window=window,
                stack=stack,
                temperature=temperature,
            )
            path = save_incident_logs(incident_logs, output_dir, overwrite=overwrite)
            saved_paths.append(path)
            logger.info(
                "Saved %d log records for %s -> %s",
                len(incident_logs.records),
                scenario.scenario_id,
                path,
            )
            if progress is not None:
                progress.update(
                    task_id, advance=1, description=f"Incident logs ({scenario.scenario_id})"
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
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory for Stage 2 incident log JSON files."),
    ] = DEFAULT_INCIDENT_LOGS_DIR,
    schedule_path: Annotated[
        Path,
        typer.Option("--schedule", help="Path to deterministic scenario time-window schedule JSON."),
    ] = DEFAULT_SCHEDULE_PATH,
    stack_path: Annotated[
        Path,
        typer.Option("--stack", help="Path to shared stack context JSON."),
    ] = DEFAULT_STACK_PATH,
    scenario_id: Annotated[
        str | None,
        typer.Option("--id", help="Generate logs for a single approved scenario ID (e.g., scn-001)."),
    ] = None,
    count: Annotated[
        int | None,
        typer.Option("--count", "-n", min=1, help="Max number of pending scenarios to generate logs for."),
    ] = None,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for deterministic time-window scheduling."),
    ] = DEFAULT_SEED,
    cooldown_minutes: Annotated[
        int,
        typer.Option("--cooldown-minutes", min=0, help="Minimum gap between overlapping service/env windows."),
    ] = DEFAULT_COOLDOWN_MINUTES,
    temperature: Annotated[
        float,
        typer.Option("--temperature", "-t", min=0.0, max=2.0, help="Sampling temperature override for log generation."),
    ] = DEFAULT_LOG_TEMPERATURE,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Regenerate and overwrite existing incident log files."),
    ] = False,
) -> None:
    """Stage 2: Schedule approved scenarios and generate incident log sequences via LLM."""
    configure_rich_logging()

    settings = get_settings()
    generator = get_generator(settings.rag_llm)
    stack = load_stack_context(stack_path)

    saved = generate_incident_logs_batch(
        generator,
        stack=stack,
        scenarios_dir=scenarios_dir,
        output_dir=output_dir,
        schedule_path=schedule_path,
        target_id=scenario_id,
        count=count,
        seed=seed,
        cooldown_minutes=cooldown_minutes,
        temperature=temperature,
        overwrite=overwrite,
        show_progress=True,
    )
    if not saved:
        typer.echo("No eligible approved scenarios found for incident log generation.")
        return

    typer.echo(f"Generated incident logs for {len(saved)} scenario(s):")
    for path in saved:
        typer.echo(f"  - {path}")
