from ragdologist.evaluation.benchmark_gen.models import (
    Scenario,
    ScenarioGoldenQueries,
    ScenarioIncidentLogs,
)
from ragdologist.models.api.llm_context import BuiltContext

PROMPT_VERSION = "v1.1"

SYSTEM_PROMPT = """You are a senior SRE creating evidence-grounded ground truth annotations for an incident investigation benchmark.

Your output is a PROPOSAL that will be deterministically validated and human-reviewed.

Rules:
- Produce EXACTLY one ground truth entry per input `query_id`, preserving the exact `query_id`.
- `relevant_record_ids`: include ONLY the minimal subset of log `record_id` values genuinely needed to answer the question. Do NOT automatically select all logs in the scenario. For `insufficient_evidence` questions, include only records that provide partial context if any (or an empty list).
- `expected_findings`: a concise list of short, atomic factual statements supported STRICTLY by the cited logs. Do NOT invent facts absent from the logs (no fabricated commit SHAs, engineer names, versions, or metrics). Clearly separate what is directly observed from what is missing when `expected_insufficient_evidence=true`.
- `expected_affected_services`: list ONLY services from the scenario's `services` list that are actually affected according to the logs (empty list for `normal_operation` scenarios or when no service is affected).
- `expected_constraints`: extract explicit temporal (`start_time`, `end_time` in UTC ISO-8601) and metadata (`environment`, `service`, `severity`, etc.) filters explicitly mentioned in the question. Leave empty/null if the question does not constrain them. Never produce a zero-second window (`start_time == end_time`); when a question says "around <timestamp>", widen to a realistic window (e.g., the enclosing minute or ±1 minute).
- `expected_insufficient_evidence`: set `true` if the available logs cannot answer the question completely; otherwise `false`.
"""


def build_ground_truths_context(
    *,
    scenario: Scenario,
    incident_logs: ScenarioIncidentLogs,
    queries: ScenarioGoldenQueries,
) -> BuiltContext:
    log_lines = []
    for rec in incident_logs.records:
        ev = rec.event
        ts = ev.timestamp.strftime("%Y-%m-%dT%H:%M:%SZ") if ev.timestamp else "n/a"
        sev = ev.severity.value if ev.severity else "n/a"
        meta = f" | meta={ev.metadata}" if ev.metadata else ""
        log_lines.append(
            f"- [{rec.record_id}] {ts} | {sev} | {ev.service} | {rec.phase.value} | {ev.message}{meta}"
        )

    query_lines = []
    for q in queries.queries:
        tags = ", ".join(t.value for t in q.tags)
        query_lines.append(
            f"- [{q.query_id}] category={q.category.value} | tags=[{tags}] | question={q.question}"
        )

    window_str = (
        f"{incident_logs.window_start.strftime('%Y-%m-%dT%H:%M:%SZ')} -> "
        f"{incident_logs.window_end.strftime('%Y-%m-%dT%H:%M:%SZ')}"
    )

    user_prompt = (
        f"Propose structured ground truth annotations for every query below.\n\n"
        f"Scenario ({scenario.scenario_id}):\n"
        f"- Category: {scenario.category.value}\n"
        f"- Environment: {scenario.environment}\n"
        f"- Allowed services: {', '.join(scenario.services)}\n"
        f"- is_incident: {scenario.is_incident}\n"
        f"- Assigned UTC window: {window_str}\n\n"
        f"Available logs ({len(incident_logs.records)} records):\n"
        + "\n".join(log_lines)
        + "\n\n"
        f"Queries ({len(queries.queries)}):\n"
        + "\n".join(query_lines)
    )

    return BuiltContext(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        used_results=[],
        token_count=0,
    )
