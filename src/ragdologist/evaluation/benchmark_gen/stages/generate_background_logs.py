import json
import logging
import random
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import typer

from ragdologist.evaluation.benchmark_gen.io import (
    load_all_incident_logs,
    load_all_scenarios,
    load_schedule,
    load_stack_context,
)
from ragdologist.evaluation.benchmark_gen.models import (
    BackgroundLogRecord,
    BackgroundLogsMetadata,
    BackgroundLogTemplate,
    BackgroundTemplateCatalog,
    ReviewStatus,
    ScenarioSchedule,
    ScenarioWindow,
    StackContext,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_incident_logs import (
    DEFAULT_INCIDENT_LOGS_DIR,
    DEFAULT_SCHEDULE_PATH,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_scenarios import (
    DEFAULT_SCENARIOS_DIR,
    DEFAULT_STACK_PATH,
)
from ragdologist.models.logs.log_event import LogEvent, LogSeverity
from ragdologist.services.parser.logs.log_event_normalize import normalize_timestamp
from ragdologist.types import JsonValue

logger = logging.getLogger(__name__)

DEFAULT_TEMPLATES_PATH = Path("evaluation/benchmark/config/background_templates.json")
DEFAULT_BACKGROUND_LOGS_DIR = Path("evaluation/benchmark/data/background_logs")
DEFAULT_COUNT = 800
DEFAULT_SEED = 42
DEFAULT_BUFFER_MINUTES = 5

_ENDPOINTS: tuple[str, ...] = (
    "/v1/health",
    "/v1/catalog/products",
    "/v1/orders",
    "/v1/auth/session",
    "/v1/search",
    "/v1/recommendations",
)


class BackgroundGenerationError(RuntimeError):
    """Raised when background template loading or generation fails validation."""


def load_background_templates(path: Path) -> BackgroundTemplateCatalog:
    catalog = BackgroundTemplateCatalog.model_validate_json(
        path.read_text(encoding="utf-8")
    )
    for tpl in catalog.templates:
        if tpl.severity in (LogSeverity.ERROR, LogSeverity.CRITICAL):
            raise BackgroundGenerationError(
                f"Background template '{tpl.template_id}' must not use severity {tpl.severity.value}"
            )
    return catalog


def _random_timestamp(rng: random.Random, start: datetime, end: datetime) -> datetime:
    total_seconds = int((end - start).total_seconds())
    offset = rng.randint(0, max(total_seconds, 0))
    return (start + timedelta(seconds=offset)).astimezone(UTC)


def _is_inside_incident_window(
    timestamp: datetime,
    environment: str,
    service: str,
    incident_windows: Sequence[ScenarioWindow],
    buffer: timedelta,
) -> bool:
    for win in incident_windows:
        if win.environment != environment:
            continue
        if service not in win.services:
            continue
        if win.window_start - buffer <= timestamp <= win.window_end + buffer:
            return True
    return False


def _render_template(
    tpl: BackgroundLogTemplate,
    *,
    service: str,
    rng: random.Random,
) -> tuple[str, dict[str, JsonValue]]:
    endpoint = rng.choice(_ENDPOINTS)
    latency_ms = round(rng.uniform(4.0, 145.0), 1)
    request_id = f"req-{rng.randint(100000, 999999)}"
    message = tpl.message.format(
        service=service,
        endpoint=endpoint,
        latency_ms=latency_ms,
        request_id=request_id,
    )
    metadata: dict[str, JsonValue] = dict(tpl.metadata)
    if "{latency_ms}" in tpl.message:
        metadata["latency_ms"] = latency_ms
    if "{endpoint}" in tpl.message:
        metadata["endpoint"] = endpoint
    metadata["request_id"] = request_id
    return message, metadata


def generate_background_logs(
    *,
    catalog: BackgroundTemplateCatalog,
    stack: StackContext,
    schedule: ScenarioSchedule,
    incident_scenario_ids: set[str],
    reserved_ids: set[str],
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
    buffer_minutes: int = DEFAULT_BUFFER_MINUTES,
    max_attempts_multiplier: int = 20,
) -> tuple[list[BackgroundLogRecord], BackgroundLogsMetadata]:
    """Deterministically generate background logs avoiding active incident windows."""
    if count < 1:
        raise BackgroundGenerationError(f"count must be >= 1, got {count}")
    if buffer_minutes < 0:
        raise BackgroundGenerationError(f"buffer_minutes must be >= 0, got {buffer_minutes}")

    stack_services = list(stack.service_names)
    for tpl in catalog.templates:
        if tpl.services:
            unknown = sorted(set(tpl.services) - stack.service_names)
            if unknown:
                raise BackgroundGenerationError(
                    f"Template '{tpl.template_id}' references unknown service(s): {', '.join(unknown)}"
                )

    incident_windows = [
        win
        for sid, win in schedule.windows.items()
        if sid in incident_scenario_ids
    ]
    buffer = timedelta(minutes=buffer_minutes)
    rng = random.Random(seed)
    records: list[BackgroundLogRecord] = []
    seq = 1
    attempts = 0
    max_attempts = max(count * max_attempts_multiplier, 100)

    while len(records) < count and attempts < max_attempts:
        attempts += 1
        tpl = rng.choice(catalog.templates)
        candidate_services = tpl.services if tpl.services else stack_services
        service = rng.choice(candidate_services)
        environment = rng.choice(stack.environments)
        ts = _random_timestamp(rng, schedule.timeline_start, schedule.timeline_end)

        if _is_inside_incident_window(ts, environment, service, incident_windows, buffer):
            continue

        record_id = f"bg-{seq:04d}"
        while record_id in reserved_ids:
            seq += 1
            record_id = f"bg-{seq:04d}"
        seq += 1

        message, metadata = _render_template(tpl, service=service, rng=rng)
        event = LogEvent(
            timestamp=ts,
            service=service,
            severity=tpl.severity,
            message=message,
            metadata=metadata,
        )
        records.append(
            BackgroundLogRecord(
                record_id=record_id,
                environment=environment,
                category=tpl.category,
                template_id=tpl.template_id,
                event=event,
            )
        )

    if len(records) != count:
        raise BackgroundGenerationError(
            f"Could only generate {len(records)}/{count} background logs "
            f"within {max_attempts} attempts."
        )

    records.sort(key=lambda r: normalize_timestamp(r.event.timestamp))
    meta = BackgroundLogsMetadata(
        seed=seed,
        count=len(records),
        timeline_start=schedule.timeline_start,
        timeline_end=schedule.timeline_end,
        buffer_minutes=buffer_minutes,
        templates_version=catalog.version,
        stack_name=stack.name,
        stack_version=stack.version,
        excluded_incident_windows=len(incident_windows),
    )
    return records, meta


def write_background_logs(
    records: Sequence[BackgroundLogRecord],
    metadata: BackgroundLogsMetadata,
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "background.jsonl"
    meta_path = output_dir / "metadata.json"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")

    meta_path.write_text(
        json.dumps(metadata.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return jsonl_path, meta_path


def run(
    count: Annotated[
        int,
        typer.Option("--count", "-n", min=1, help="Number of background log events to generate."),
    ] = DEFAULT_COUNT,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for reproducible generation."),
    ] = DEFAULT_SEED,
    buffer_minutes: Annotated[
        int,
        typer.Option("--buffer-minutes", min=0, help="Guard buffer around incident windows."),
    ] = DEFAULT_BUFFER_MINUTES,
    templates_path: Annotated[
        Path,
        typer.Option("--templates", help="Path to reusable background templates JSON."),
    ] = DEFAULT_TEMPLATES_PATH,
    stack_path: Annotated[
        Path,
        typer.Option("--stack", help="Path to shared stack context JSON."),
    ] = DEFAULT_STACK_PATH,
    schedule_path: Annotated[
        Path,
        typer.Option("--schedule", help="Path to Stage 2 schedule JSON."),
    ] = DEFAULT_SCHEDULE_PATH,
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
        typer.Option("--output-dir", help="Directory for Stage 3 background log outputs."),
    ] = DEFAULT_BACKGROUND_LOGS_DIR,
) -> None:
    """Stage 3: Deterministically generate synthetic background logs avoiding incident windows."""
    logging.basicConfig(level=logging.INFO)

    catalog = load_background_templates(templates_path)
    stack = load_stack_context(stack_path)
    schedule = load_schedule(schedule_path)
    scenarios = load_all_scenarios(scenarios_dir)
    incident_scenario_ids = {
        s.scenario_id
        for s in scenarios
        if s.review_status == ReviewStatus.APPROVED and s.is_incident
    }

    reserved_ids: set[str] = set()
    for item in load_all_incident_logs(incident_logs_dir):
        for rec in item.records:
            reserved_ids.add(rec.record_id)

    records, meta = generate_background_logs(
        catalog=catalog,
        stack=stack,
        schedule=schedule,
        incident_scenario_ids=incident_scenario_ids,
        reserved_ids=reserved_ids,
        count=count,
        seed=seed,
        buffer_minutes=buffer_minutes,
    )
    jsonl_path, meta_path = write_background_logs(records, meta, output_dir)
    typer.echo(
        f"Generated {len(records)} background log(s) (excluded {meta.excluded_incident_windows} incident window(s)):"
    )
    typer.echo(f"  - {jsonl_path}")
    typer.echo(f"  - {meta_path}")
