import random
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from ragdologist.evaluation.benchmark_gen.models import (
    Scenario,
    ScenarioComplexity,
    ScenarioSchedule,
    ScenarioWindow,
)

DEFAULT_TIMELINE_START = datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC)
DEFAULT_TIMELINE_END = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
DEFAULT_COOLDOWN_MINUTES = 60
DEFAULT_SEED = 42

DURATION_MINUTES_BY_COMPLEXITY: dict[ScenarioComplexity, int] = {
    ScenarioComplexity.SIMPLE: 15,
    ScenarioComplexity.MODERATE: 30,
    ScenarioComplexity.COMPLEX: 60,
}


class ScheduleError(RuntimeError):
    """Raised when scenarios cannot be placed onto the timeline without conflicts."""


def _conflicts(
    candidate_start: datetime,
    candidate_end: datetime,
    candidate_env: str,
    candidate_services: set[str],
    existing: Sequence[ScenarioWindow],
    cooldown: timedelta,
) -> bool:
    for win in existing:
        if win.environment != candidate_env:
            continue
        if not candidate_services.intersection(win.services):
            continue
        # Reject if [candidate_start, candidate_end] overlaps [win.start - cooldown, win.end + cooldown]
        if candidate_start <= win.window_end + cooldown and candidate_end >= win.window_start - cooldown:
            return True
    return False


def schedule_scenarios(
    scenarios: Sequence[Scenario],
    *,
    existing_schedule: ScenarioSchedule | None = None,
    seed: int = DEFAULT_SEED,
    timeline_start: datetime = DEFAULT_TIMELINE_START,
    timeline_end: datetime = DEFAULT_TIMELINE_END,
    cooldown_minutes: int = DEFAULT_COOLDOWN_MINUTES,
    max_attempts: int = 500,
) -> ScenarioSchedule:
    """Deterministically assign non-overlapping UTC windows to scenarios sharing (env, service).

    Existing windows in `existing_schedule` are preserved verbatim so incremental
    runs stay stable across Stage 2/3/4/5.
    """
    if timeline_start >= timeline_end:
        raise ScheduleError("timeline_start must be strictly before timeline_end")
    if cooldown_minutes < 0:
        raise ScheduleError("cooldown_minutes must be >= 0")

    if existing_schedule is not None:
        windows = dict(existing_schedule.windows)
        timeline_start = existing_schedule.timeline_start
        timeline_end = existing_schedule.timeline_end
        cooldown_minutes = existing_schedule.cooldown_minutes
        seed = existing_schedule.seed
    else:
        windows = {}

    rng = random.Random(seed)
    cooldown = timedelta(minutes=cooldown_minutes)

    for scenario in sorted(scenarios, key=lambda s: s.scenario_id):
        if scenario.scenario_id in windows:
            continue

        duration_min = DURATION_MINUTES_BY_COMPLEXITY[scenario.complexity]
        duration = timedelta(minutes=duration_min)
        max_start = timeline_end - duration
        if max_start <= timeline_start:
            raise ScheduleError(
                f"Timeline [{timeline_start.isoformat()}, {timeline_end.isoformat()}] "
                f"is too short for {scenario.scenario_id} ({duration_min} min)."
            )

        total_minutes = int((max_start - timeline_start).total_seconds() // 60)
        services_set = set(scenario.services)
        placed = False

        for _ in range(max_attempts):
            offset_min = rng.randint(0, max(total_minutes, 0))
            cand_start = timeline_start + timedelta(minutes=offset_min)
            cand_end = cand_start + duration
            if not _conflicts(
                cand_start,
                cand_end,
                scenario.environment,
                services_set,
                list(windows.values()),
                cooldown,
            ):
                windows[scenario.scenario_id] = ScenarioWindow(
                    scenario_id=scenario.scenario_id,
                    environment=scenario.environment,
                    services=list(scenario.services),
                    window_start=cand_start,
                    window_end=cand_end,
                )
                placed = True
                break

        if not placed:
            raise ScheduleError(
                f"Could not place scenario {scenario.scenario_id} without conflict "
                f"after {max_attempts} attempts. Expand timeline or reduce cooldown."
            )

    return ScenarioSchedule(
        seed=seed,
        timeline_start=timeline_start,
        timeline_end=timeline_end,
        cooldown_minutes=cooldown_minutes,
        windows=windows,
    )
