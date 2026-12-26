import json
import re
from pathlib import Path

from ragdologist.evaluation.benchmark_gen.models import Scenario, StackContext

_SCENARIO_ID_RE = re.compile(r"^scn-(\d+)$")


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
