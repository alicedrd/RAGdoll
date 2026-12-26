import json
import re
from pathlib import Path

from ragdologist.evaluation.benchmark_gen.models import (
    Scenario,
    ScenarioGoldenQueries,
    ScenarioGroundTruths,
    ScenarioIncidentLogs,
    ScenarioSchedule,
    StackContext,
)

_SCENARIO_ID_RE = re.compile(r"^scn-(\d+)$")
_QUERY_ID_RE = re.compile(r"^q-(\d+)$")


class BenchmarkIOError(RuntimeError):
    """Raised when benchmark artifacts fail persistence or ID integrity checks."""


def format_scenario_id(number: int) -> str:
    if number < 1:
        raise ValueError(f"Scenario number must be >= 1, got {number}")
    return f"scn-{number:03d}"


def scenario_path(scenarios_dir: Path, scenario_id: str) -> Path:
    return scenarios_dir / f"{scenario_id}.json"


def load_stack_context(path: Path) -> StackContext:
    raw = path.read_text(encoding="utf-8")
    return StackContext.model_validate_json(raw)


def load_scenario(path: Path) -> Scenario:
    raw = path.read_text(encoding="utf-8")
    return Scenario.model_validate_json(raw)


def load_all_scenarios(scenarios_dir: Path) -> list[Scenario]:
    if not scenarios_dir.exists():
        return []
    scenarios: list[Scenario] = []
    seen_ids: set[str] = set()
    for path in sorted(scenarios_dir.glob("*.json")):
        scenario = load_scenario(path)
        if scenario.scenario_id in seen_ids:
            raise BenchmarkIOError(
                f"Duplicate scenario_id '{scenario.scenario_id}' found in {path}"
            )
        seen_ids.add(scenario.scenario_id)
        scenarios.append(scenario)
    return scenarios


def next_scenario_number(scenarios_dir: Path) -> int:
    """Compute the next sequential scenario number based on existing files."""
    if not scenarios_dir.exists():
        return 1
    max_num = 0
    for path in scenarios_dir.glob("*.json"):
        match = _SCENARIO_ID_RE.match(path.stem)
        if match:
            max_num = max(max_num, int(match.group(1)))
    return max_num + 1


def save_scenario(scenario: Scenario, scenarios_dir: Path, *, overwrite: bool = False) -> Path:
    """Persist a single scenario as a readable UTF-8 JSON file."""
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    target = scenario_path(scenarios_dir, scenario.scenario_id)
    if target.exists() and not overwrite:
        raise BenchmarkIOError(
            f"Scenario file already exists: {target}. Pass overwrite=True to replace it."
        )
    payload = scenario.model_dump(mode="json")
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


def format_incident_record_id(scenario_id: str, seq: int) -> str:
    if seq < 1:
        raise ValueError(f"Record sequence number must be >= 1, got {seq}")
    return f"inc-{scenario_id}-{seq:03d}"


def load_schedule(path: Path) -> ScenarioSchedule:
    raw = path.read_text(encoding="utf-8")
    return ScenarioSchedule.model_validate_json(raw)


def save_schedule(schedule: ScenarioSchedule, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(schedule.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def incident_logs_path(incident_logs_dir: Path, scenario_id: str) -> Path:
    return incident_logs_dir / f"{scenario_id}.json"


def load_incident_logs(path: Path) -> ScenarioIncidentLogs:
    raw = path.read_text(encoding="utf-8")
    return ScenarioIncidentLogs.model_validate_json(raw)


def load_all_incident_logs(incident_logs_dir: Path) -> list[ScenarioIncidentLogs]:
    if not incident_logs_dir.exists():
        return []
    items: list[ScenarioIncidentLogs] = []
    seen_ids: set[str] = set()
    for path in sorted(incident_logs_dir.glob("*.json")):
        item = load_incident_logs(path)
        if item.scenario_id in seen_ids:
            raise BenchmarkIOError(
                f"Duplicate scenario_id '{item.scenario_id}' found in {path}"
            )
        seen_ids.add(item.scenario_id)
        items.append(item)
    return items


def save_incident_logs(
    logs: ScenarioIncidentLogs,
    incident_logs_dir: Path,
    *,
    overwrite: bool = False,
) -> Path:
    incident_logs_dir.mkdir(parents=True, exist_ok=True)
    target = incident_logs_path(incident_logs_dir, logs.scenario_id)
    if target.exists() and not overwrite:
        raise BenchmarkIOError(
            f"Incident logs file already exists: {target}. Pass overwrite=True to replace it."
        )
    target.write_text(
        json.dumps(logs.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


def format_query_id(number: int) -> str:
    if number < 1:
        raise ValueError(f"Query number must be >= 1, got {number}")
    return f"q-{number:03d}"


def queries_path(queries_dir: Path, scenario_id: str) -> Path:
    return queries_dir / f"{scenario_id}.json"


def load_queries(path: Path) -> ScenarioGoldenQueries:
    raw = path.read_text(encoding="utf-8")
    return ScenarioGoldenQueries.model_validate_json(raw)


def load_all_queries(queries_dir: Path) -> list[ScenarioGoldenQueries]:
    if not queries_dir.exists():
        return []
    items: list[ScenarioGoldenQueries] = []
    seen_sids: set[str] = set()
    seen_qids: set[str] = set()
    for path in sorted(queries_dir.glob("*.json")):
        item = load_queries(path)
        if item.scenario_id in seen_sids:
            raise BenchmarkIOError(
                f"Duplicate scenario_id '{item.scenario_id}' found in {path}"
            )
        seen_sids.add(item.scenario_id)
        for q in item.queries:
            if q.query_id in seen_qids:
                raise BenchmarkIOError(
                    f"Duplicate query_id '{q.query_id}' found in {path}"
                )
            seen_qids.add(q.query_id)
        items.append(item)
    return items


def next_query_number(queries_dir: Path) -> int:
    if not queries_dir.exists():
        return 1
    max_num = 0
    for item in load_all_queries(queries_dir):
        for q in item.queries:
            match = _QUERY_ID_RE.match(q.query_id)
            if match:
                max_num = max(max_num, int(match.group(1)))
    return max_num + 1


def save_queries(
    queries: ScenarioGoldenQueries,
    queries_dir: Path,
    *,
    overwrite: bool = False,
) -> Path:
    queries_dir.mkdir(parents=True, exist_ok=True)
    target = queries_path(queries_dir, queries.scenario_id)
    if target.exists() and not overwrite:
        raise BenchmarkIOError(
            f"Queries file already exists: {target}. Pass overwrite=True to replace it."
        )
    target.write_text(
        json.dumps(queries.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


def ground_truths_path(ground_truths_dir: Path, scenario_id: str) -> Path:
    return ground_truths_dir / f"{scenario_id}.json"


def load_ground_truths(path: Path) -> ScenarioGroundTruths:
    raw = path.read_text(encoding="utf-8")
    return ScenarioGroundTruths.model_validate_json(raw)


def load_all_ground_truths(ground_truths_dir: Path) -> list[ScenarioGroundTruths]:
    if not ground_truths_dir.exists():
        return []
    items: list[ScenarioGroundTruths] = []
    seen_sids: set[str] = set()
    seen_qids: set[str] = set()
    for path in sorted(ground_truths_dir.glob("*.json")):
        item = load_ground_truths(path)
        if item.scenario_id in seen_sids:
            raise BenchmarkIOError(
                f"Duplicate scenario_id '{item.scenario_id}' found in {path}"
            )
        seen_sids.add(item.scenario_id)
        for gt in item.ground_truths:
            if gt.query_id in seen_qids:
                raise BenchmarkIOError(
                    f"Duplicate query_id '{gt.query_id}' found in {path}"
                )
            seen_qids.add(gt.query_id)
        items.append(item)
    return items


def save_ground_truths(
    ground_truths: ScenarioGroundTruths,
    ground_truths_dir: Path,
    *,
    overwrite: bool = False,
) -> Path:
    ground_truths_dir.mkdir(parents=True, exist_ok=True)
    target = ground_truths_path(ground_truths_dir, ground_truths.scenario_id)
    if target.exists() and not overwrite:
        raise BenchmarkIOError(
            f"Ground truths file already exists: {target}. Pass overwrite=True to replace it."
        )
    target.write_text(
        json.dumps(ground_truths.model_dump(mode="json"), indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    return target
