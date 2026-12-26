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
    load_all_scenarios,
    load_stack_context,
    save_scenario,
)
from ragdologist.evaluation.benchmark_gen.models import (
    ReviewStatus,
    Scenario,
    ScenarioDraft,
)
from ragdologist.evaluation.benchmark_gen.stages.generate_scenarios import (
    DEFAULT_SCENARIOS_DIR,
    DEFAULT_STACK_PATH,
    _validate_draft_consistency,
)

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
