from ragdologist.evaluation.benchmark_gen.models import (
    Scenario,
    ScenarioIncidentLogs,
)
from ragdologist.models.api.llm_context import BuiltContext

PROMPT_VERSION = "v1.1"

SYSTEM_PROMPT = """You are a senior SRE writing realistic incident investigation questions for an evaluation benchmark.

Rules:
- Questions must sound like natural questions an on-call engineer would ask during investigation or postmortem.
- Do NOT copy the scenario title or description verbatim.
- Do NOT reveal the answer or root cause inside the question.
- Mix retrieval traits via `tags`:
  - `semantic`: natural-language phrasing without relying on exact error codes.
  - `lexical`: includes an exact error token, env var, table, hostname, or exception name from the logs.
  - `temporal`: explicitly scopes the question to the incident date or time window. Whenever referencing a clock time (e.g., "02:25 UTC"), ALWAYS include the full calendar date (e.g., "on 2026-12-30 between 02:25 and 02:30 UTC") so the question is unambiguous without external filters.
  - `metadata_filtered`: explicitly scopes by environment (e.g., prod/staging/dev), service, or severity.
  - `multi_hop`: requires combining multiple log records or services.
  - `insufficient_evidence`: asks for something genuinely absent from the provided logs (e.g., commit SHA, who triggered a deploy, financial impact, or unaffected region).
- Choose one primary `category` describing the investigation intent: `root_cause`, `timeline`, `impact`, `recovery`, `multi_hop`, or `insufficient_evidence`.
- If `category` is `insufficient_evidence`, include `insufficient_evidence` in `tags`.
- If `category` is `multi_hop`, include `multi_hop` in `tags`.
- For `normal_operation` scenarios (`is_incident=false`), ask realistic operational verification questions (e.g., whether an incident occurred, what routine activity ran, or if errors happened) — do NOT use `recovery`.
- Ensure all questions for the scenario are distinct and cover varied categories and difficulty levels (`easy`, `medium`, `hard`).
"""


def build_queries_context(
    *,
    scenario: Scenario,
    incident_logs: ScenarioIncidentLogs,
    per_scenario: int,
) -> BuiltContext:
    log_lines = []
    for rec in incident_logs.records:
        ev = rec.event
        ts = ev.timestamp.strftime("%Y-%m-%dT%H:%M:%SZ") if ev.timestamp else "n/a"
        sev = ev.severity.value if ev.severity else "n/a"
        meta = f" | meta={ev.metadata}" if ev.metadata else ""
        log_lines.append(f"- [{rec.record_id}] {ts} | {sev} | {ev.service} | {rec.phase.value} | {ev.message}{meta}")

    logs_block = "\n".join(log_lines)
    window_str = (
        f"{incident_logs.window_start.strftime('%Y-%m-%dT%H:%M:%SZ')} -> "
        f"{incident_logs.window_end.strftime('%Y-%m-%dT%H:%M:%SZ')}"
    )

    user_prompt = (
        f"Generate EXACTLY {per_scenario} diverse investigation questions for this scenario and its logs.\n\n"
        f"Scenario ({scenario.scenario_id}):\n"
        f"- Category: {scenario.category.value}\n"
        f"- Complexity: {scenario.complexity.value}\n"
        f"- Environment: {scenario.environment}\n"
        f"- Services: {', '.join(scenario.services)}\n"
        f"- is_incident: {scenario.is_incident}\n"
        f"- has_recovery: {scenario.has_recovery}\n"
        f"- Assigned UTC window: {window_str}\n"
        f"- Description: {scenario.description}\n\n"
        f"Logs ({len(incident_logs.records)} records):\n"
        f"{logs_block}\n\n"
        "Remember:\n"
        "- Do NOT return ground truth answers or record IDs — only the questions, category, difficulty, and tags.\n"
        "- Include at least one question that uses the date/environment scope when natural, and vary phrasing across engineers (terse lexical lookup vs. semantic investigation)."
    )

    return BuiltContext(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        used_results=[],
        token_count=0,
    )
