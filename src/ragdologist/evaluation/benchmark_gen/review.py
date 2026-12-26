import json
import os
import shlex
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel, ValidationError

from ragdologist.evaluation.benchmark_gen.io import (
    load_all_ground_truths,
    load_all_incident_logs,
    load_all_queries,
    load_all_scenarios,
    load_stack_context,
    save_ground_truths,
    save_incident_logs,
    save_queries,
    save_scenario,
)
from ragdologist.evaluation.benchmark_gen.models import (
    GoldenQueryBatchDraft,
    GoldenQueryDraft,
    ReviewStatus,
    Scenario,
    ScenarioDraft,
    ScenarioGoldenQueries,
    ScenarioGroundTruths,
    ScenarioIncidentLogs,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_ground_truths import (
    DEFAULT_GROUND_TRUTHS_DIR,
    validate_ground_truths_records,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_incident_logs import (
    DEFAULT_INCIDENT_LOGS_DIR,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_queries import (
    DEFAULT_QUERIES_DIR,
    validate_queries_draft,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_scenarios import (
    DEFAULT_SCENARIOS_DIR,
    DEFAULT_STACK_PATH,
    _validate_draft_consistency,
)
from ragdologist.models.logs.log_event import LogSeverity
from ragdologist.services.parser.logs.log_event_normalize import normalize_timestamp

review_app = typer.Typer(
    help="Interactively review generated benchmark artifacts.",
    no_args_is_help=True,
)


@dataclass
class ReviewStats:
    approved: int = 0
    rejected: int = 0
    skipped: int = 0
    edited: int = 0

    def summary(self) -> str:
        return (
            f"approved={self.approved}, rejected={self.rejected}, "
            f"skipped={self.skipped}, edited={self.edited}"
        )


def _open_in_editor(raw_text: str, suffix: str = ".json") -> str:
    editor_cmd = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "nano"
    with tempfile.NamedTemporaryFile(
        mode="w+", suffix=suffix, encoding="utf-8", delete=False
    ) as tmp:
        tmp.write(raw_text)
        tmp_path = Path(tmp.name)

    try:
        subprocess.run([*shlex.split(editor_cmd), str(tmp_path)], check=True)
        return tmp_path.read_text(encoding="utf-8")
    finally:
        tmp_path.unlink(missing_ok=True)


def run_review_loop[TItem: BaseModel](
    items: list[TItem],
    *,
    get_id: Callable[[TItem], str],
    get_status: Callable[[TItem], ReviewStatus],
    update_review: Callable[[TItem, ReviewStatus, str | None], TItem],
    render: Callable[[TItem], str],
    save: Callable[[TItem], Path],
    validate: Callable[[TItem], None] | None = None,
    status_filter: ReviewStatus | None = ReviewStatus.PENDING,
    target_id: str | None = None,
    prompt_fn: Callable[[str], str] | None = None,
    echo_fn: Callable[[str], None] = typer.echo,
    edit_fn: Callable[[str], str] = _open_in_editor,
) -> ReviewStats:
    """Generic interactive review loop reusable across benchmark stages."""
    ask = prompt_fn or (lambda msg: typer.prompt(msg, default="s"))
    stats = ReviewStats()

    candidates = [
        item
        for item in items
        if (target_id is None or get_id(item) == target_id)
        and (status_filter is None or get_status(item) == status_filter)
    ]
    if not candidates:
        echo_fn("No items match the current review filter.")
        return stats

    total = len(candidates)
    for idx, item in enumerate(candidates, start=1):
        current = item
        item_id = get_id(current)

        while True:
            echo_fn("")
            echo_fn(f"=== [{idx}/{total}] {item_id} (status: {get_status(current).value}) ===")
            echo_fn(render(current))
            echo_fn("")

            choice = ask("Action [a]pprove / [e]dit / [r]eject / [s]kip / [q]uit").strip().lower()

            if choice in ("a", "approve"):
                current = update_review(current, ReviewStatus.APPROVED, None)
                saved = save(current)
                stats.approved += 1
                echo_fn(f"Approved {item_id} -> {saved}")
                break

            if choice in ("r", "reject"):
                note_raw = ask("Rejection reason (optional, press Enter to skip)").strip()
                notes = note_raw or None
                current = update_review(current, ReviewStatus.REJECTED, notes)
                saved = save(current)
                stats.rejected += 1
                echo_fn(f"Rejected {item_id} -> {saved}")
                break

            if choice in ("s", "skip"):
                current = update_review(current, ReviewStatus.SKIPPED, None)
                saved = save(current)
                stats.skipped += 1
                echo_fn(f"Skipped {item_id} -> {saved}")
                break

            if choice in ("e", "edit"):
                edited_raw = json.dumps(
                    current.model_dump(mode="json"), indent=2, ensure_ascii=False
                ) + "\n"
                try:
                    new_raw = edit_fn(edited_raw)
                    updated = type(current).model_validate_json(new_raw)
                    if validate is not None:
                        validate(updated)
                except (ValidationError, ValueError, json.JSONDecodeError, OSError, subprocess.CalledProcessError) as exc:
                    echo_fn(f"[!] Edit rejected: {exc}")
                    continue

                current = updated
                save(current)
                stats.edited += 1
                echo_fn(f"Saved edits for {item_id}; re-displaying for decision.")
                continue

            if choice in ("q", "quit"):
                echo_fn(f"Stopped early. Summary: {stats.summary()}")
                return stats

            echo_fn("Unknown action. Use a, e, r, s, or q.")

    echo_fn("")
    echo_fn(f"Review complete. Summary: {stats.summary()}")
    return stats


def render_scenario(scenario: Scenario) -> str:
    """Format a Scenario cleanly for terminal review."""
    flags = [
        f"incident={scenario.is_incident}",
        f"recovery={scenario.has_recovery}",
    ]
    meta = scenario.generation_metadata
    lines = [
        f"Title:       {scenario.title}",
        f"Category:    {scenario.category.value} | Complexity: {scenario.complexity.value} | Env: {scenario.environment}",
        f"Services:    {', '.join(scenario.services)}",
        f"Flags:       {', '.join(flags)}",
        f"Description: {scenario.description}",
        f"Context:     {scenario.incident_context}",
        f"Expected:    {scenario.expected_behavior}",
        f"Temporal:    {scenario.temporal_pattern}",
        f"Generated:   model={meta.model}, prompt={meta.prompt_version}, stack={meta.stack_name}@{meta.stack_version}",
    ]
    if scenario.review_notes:
        lines.append(f"Notes:       {scenario.review_notes}")
    return "\n".join(lines)


@review_app.command("scenarios")
def review_scenarios(
    scenarios_dir: Annotated[
        Path,
        typer.Option("--dir", help="Directory containing scenario JSON files."),
    ] = DEFAULT_SCENARIOS_DIR,
    stack_path: Annotated[
        Path,
        typer.Option("--stack", help="Path to shared stack context JSON for edit validation."),
    ] = DEFAULT_STACK_PATH,
    status: Annotated[
        str,
        typer.Option("--status", help="Filter by review status (pending/approved/rejected/skipped/all)."),
    ] = ReviewStatus.PENDING.value,
    scenario_id: Annotated[
        str | None,
        typer.Option("--id", help="Review a single scenario by ID (e.g., scn-001)."),
    ] = None,
) -> None:
    """Review Stage 1 scenario JSON files."""
    if status == "all":
        status_filter: ReviewStatus | None = None
    else:
        try:
            status_filter = ReviewStatus(status)
        except ValueError as exc:
            raise typer.BadParameter(
                f"Invalid status '{status}'. Choose pending, approved, rejected, skipped, or all."
            ) from exc

    scenarios = load_all_scenarios(scenarios_dir)
    stack = load_stack_context(stack_path)

    def _validate_scenario(item: Scenario) -> None:
        draft = ScenarioDraft.model_validate(item.model_dump())
        _validate_draft_consistency(draft, stack)

    def _update_review(item: Scenario, new_status: ReviewStatus, notes: str | None) -> Scenario:
        return item.model_copy(
            update={
                "review_status": new_status,
                "review_notes": notes if notes is not None else item.review_notes,
            }
        )

    run_review_loop(
        scenarios,
        get_id=lambda s: s.scenario_id,
        get_status=lambda s: s.review_status,
        update_review=_update_review,
        render=render_scenario,
        save=lambda s: save_scenario(s, scenarios_dir, overwrite=True),
        validate=_validate_scenario,
        status_filter=status_filter,
        target_id=scenario_id,
    )


def render_incident_logs(item: ScenarioIncidentLogs) -> str:
    """Format a ScenarioIncidentLogs batch cleanly for terminal review."""
    meta = item.generation_metadata
    lines = [
        f"Scenario:    {item.scenario_id} | Env: {item.environment}",
        f"Window:      {item.window_start.strftime('%Y-%m-%dT%H:%M:%SZ')} -> {item.window_end.strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"Records:     {len(item.records)} | Generated: model={meta.model}, prompt={meta.prompt_version}",
        "---",
    ]
    for rec in item.records:
        ev = rec.event
        ts = ev.timestamp.strftime("%H:%M:%SZ") if ev.timestamp else "n/a"
        sev = ev.severity.value if ev.severity else "n/a"
        lines.append(
            f"  [{rec.record_id}] {ts} | {sev:<8} | {ev.service:<18} | {rec.phase.value:<11} | {ev.message}"
        )
    if item.review_notes:
        lines.append(f"Notes:       {item.review_notes}")
    return "\n".join(lines)


@review_app.command("incident-logs")
def review_incident_logs(
    incident_logs_dir: Annotated[
        Path,
        typer.Option("--dir", help="Directory containing Stage 2 incident log JSON files."),
    ] = DEFAULT_INCIDENT_LOGS_DIR,
    scenarios_dir: Annotated[
        Path,
        typer.Option("--scenarios-dir", help="Directory containing Stage 1 scenario JSON files for validation."),
    ] = DEFAULT_SCENARIOS_DIR,
    status: Annotated[
        str,
        typer.Option("--status", help="Filter by review status (pending/approved/rejected/skipped/all)."),
    ] = ReviewStatus.PENDING.value,
    scenario_id: Annotated[
        str | None,
        typer.Option("--id", help="Review incident logs for a single scenario ID (e.g., scn-001)."),
    ] = None,
) -> None:
    """Review Stage 2 incident log sequences (grouped per scenario)."""
    if status == "all":
        status_filter: ReviewStatus | None = None
    else:
        try:
            status_filter = ReviewStatus(status)
        except ValueError as exc:
            raise typer.BadParameter(
                f"Invalid status '{status}'. Choose pending, approved, rejected, skipped, or all."
            ) from exc

    items = load_all_incident_logs(incident_logs_dir)
    scenarios_by_id = {s.scenario_id: s for s in load_all_scenarios(scenarios_dir)}

    def _validate_item(item: ScenarioIncidentLogs) -> None:
        scenario = scenarios_by_id.get(item.scenario_id)
        for rec in item.records:
            ts = normalize_timestamp(rec.event.timestamp)
            if ts < item.window_start or ts > item.window_end:
                raise ValueError(
                    f"Record {rec.record_id} timestamp {ts.isoformat()} outside assigned window."
                )
            if scenario is not None:
                if rec.event.service not in scenario.services:
                    raise ValueError(
                        f"Record {rec.record_id} uses unknown service '{rec.event.service}'."
                    )
                if not scenario.is_incident and rec.event.severity in (
                    LogSeverity.ERROR,
                    LogSeverity.CRITICAL,
                ):
                    raise ValueError(
                        f"Normal-operation scenario {scenario.scenario_id} has forbidden severity {rec.event.severity}."
                    )

    def _update_review(
        item: ScenarioIncidentLogs, new_status: ReviewStatus, notes: str | None
    ) -> ScenarioIncidentLogs:
        return item.model_copy(
            update={
                "review_status": new_status,
                "review_notes": notes if notes is not None else item.review_notes,
            }
        )

    run_review_loop(
        items,
        get_id=lambda i: i.scenario_id,
        get_status=lambda i: i.review_status,
        update_review=_update_review,
        render=render_incident_logs,
        save=lambda i: save_incident_logs(i, incident_logs_dir, overwrite=True),
        validate=_validate_item,
        status_filter=status_filter,
        target_id=scenario_id,
    )


def render_queries(item: ScenarioGoldenQueries) -> str:
    """Format a ScenarioGoldenQueries batch cleanly for terminal review."""
    meta = item.generation_metadata
    lines = [
        f"Scenario:    {item.scenario_id} | Queries: {len(item.queries)}",
        f"Generated:   model={meta.model}, prompt={meta.prompt_version}",
        "---",
    ]
    for q in item.queries:
        tags = ", ".join(t.value for t in q.tags)
        lines.append(
            f"  [{q.query_id}] {q.category.value} | {q.difficulty.value} | [{tags}]\n"
            f"           {q.question}"
        )
    if item.review_notes:
        lines.append(f"Notes:       {item.review_notes}")
    return "\n".join(lines)


@review_app.command("queries")
def review_queries(
    queries_dir: Annotated[
        Path,
        typer.Option("--dir", help="Directory containing Stage 4 query JSON files."),
    ] = DEFAULT_QUERIES_DIR,
    scenarios_dir: Annotated[
        Path,
        typer.Option("--scenarios-dir", help="Directory containing Stage 1 scenario JSON files."),
    ] = DEFAULT_SCENARIOS_DIR,
    incident_logs_dir: Annotated[
        Path,
        typer.Option("--incident-logs-dir", help="Directory containing Stage 2 incident log JSON files."),
    ] = DEFAULT_INCIDENT_LOGS_DIR,
    status: Annotated[
        str,
        typer.Option("--status", help="Filter by review status (pending/approved/rejected/skipped/all)."),
    ] = ReviewStatus.PENDING.value,
    scenario_id: Annotated[
        str | None,
        typer.Option("--id", help="Review queries for a single scenario ID (e.g., scn-001)."),
    ] = None,
) -> None:
    """Review Stage 4 golden queries (grouped per scenario)."""
    if status == "all":
        status_filter: ReviewStatus | None = None
    else:
        try:
            status_filter = ReviewStatus(status)
        except ValueError as exc:
            raise typer.BadParameter(
                f"Invalid status '{status}'. Choose pending, approved, rejected, skipped, or all."
            ) from exc

    items = load_all_queries(queries_dir)
    scenarios_by_id = {s.scenario_id: s for s in load_all_scenarios(scenarios_dir)}
    logs_by_id = {l.scenario_id: l for l in load_all_incident_logs(incident_logs_dir)}

    def _validate_item(item: ScenarioGoldenQueries) -> None:
        sc = scenarios_by_id.get(item.scenario_id)
        logs = logs_by_id.get(item.scenario_id)
        if sc is not None and logs is not None:
            draft = GoldenQueryBatchDraft(
                queries=[
                    GoldenQueryDraft(
                        question=q.question,
                        category=q.category,
                        difficulty=q.difficulty,
                        tags=q.tags,
                    )
                    for q in item.queries
                ]
            )
            validate_queries_draft(draft, sc, logs)

    def _update_review(
        item: ScenarioGoldenQueries, new_status: ReviewStatus, notes: str | None
    ) -> ScenarioGoldenQueries:
        return item.model_copy(
            update={
                "review_status": new_status,
                "review_notes": notes if notes is not None else item.review_notes,
            }
        )

    run_review_loop(
        items,
        get_id=lambda i: i.scenario_id,
        get_status=lambda i: i.review_status,
        update_review=_update_review,
        render=render_queries,
        save=lambda i: save_queries(i, queries_dir, overwrite=True),
        validate=_validate_item,
        status_filter=status_filter,
        target_id=scenario_id,
    )


def render_ground_truths(item: ScenarioGroundTruths) -> str:
    """Format a ScenarioGroundTruths batch cleanly for terminal review."""
    meta = item.generation_metadata
    lines = [
        f"Scenario:    {item.scenario_id} | Ground truths: {len(item.ground_truths)}",
        f"Generated:   model={meta.model}, prompt={meta.prompt_version}",
        "---",
    ]
    for gt in item.ground_truths:
        rids = ", ".join(gt.relevant_record_ids) or "none"
        svcs = ", ".join(gt.expected_affected_services) or "none"
        lines.append(
            f"  [{gt.query_id}] insufficient_evidence={gt.expected_insufficient_evidence} | "
            f"records=[{rids}] | services=[{svcs}]"
        )
        for fact in gt.expected_findings:
            lines.append(f"      - {fact}")
    if item.review_notes:
        lines.append(f"Notes:       {item.review_notes}")
    return "\n".join(lines)


@review_app.command("ground-truths")
def review_ground_truths(
    ground_truths_dir: Annotated[
        Path,
        typer.Option("--dir", help="Directory containing Stage 5 ground truth JSON files."),
    ] = DEFAULT_GROUND_TRUTHS_DIR,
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
    status: Annotated[
        str,
        typer.Option("--status", help="Filter by review status (pending/approved/rejected/skipped/all)."),
    ] = ReviewStatus.PENDING.value,
    scenario_id: Annotated[
        str | None,
        typer.Option("--id", help="Review ground truths for a single scenario ID (e.g., scn-001)."),
    ] = None,
) -> None:
    """Review Stage 5 ground truths (grouped per scenario)."""
    if status == "all":
        status_filter: ReviewStatus | None = None
    else:
        try:
            status_filter = ReviewStatus(status)
        except ValueError as exc:
            raise typer.BadParameter(
                f"Invalid status '{status}'. Choose pending, approved, rejected, skipped, or all."
            ) from exc

    items = load_all_ground_truths(ground_truths_dir)
    scenarios_by_id = {s.scenario_id: s for s in load_all_scenarios(scenarios_dir)}
    logs_by_id = {l.scenario_id: l for l in load_all_incident_logs(incident_logs_dir)}
    queries_by_id = {q.scenario_id: q for q in load_all_queries(queries_dir)}

    def _validate_item(item: ScenarioGroundTruths) -> None:
        sc = scenarios_by_id.get(item.scenario_id)
        logs = logs_by_id.get(item.scenario_id)
        qs = queries_by_id.get(item.scenario_id)
        if sc is not None and logs is not None and qs is not None:
            validate_ground_truths_records(item.ground_truths, sc, logs, qs)

    def _update_review(
        item: ScenarioGroundTruths, new_status: ReviewStatus, notes: str | None
    ) -> ScenarioGroundTruths:
        return item.model_copy(
            update={
                "review_status": new_status,
                "review_notes": notes if notes is not None else item.review_notes,
            }
        )

    run_review_loop(
        items,
        get_id=lambda i: i.scenario_id,
        get_status=lambda i: i.review_status,
        update_review=_update_review,
        render=render_ground_truths,
        save=lambda i: save_ground_truths(i, ground_truths_dir, overwrite=True),
        validate=_validate_item,
        status_filter=status_filter,
        target_id=scenario_id,
    )
