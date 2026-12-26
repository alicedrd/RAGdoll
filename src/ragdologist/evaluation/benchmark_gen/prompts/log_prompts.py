from ragdologist.evaluation.benchmark_gen.models import (
    Scenario,
    ScenarioComplexity,
    ScenarioWindow,
    StackContext,
)
from ragdologist.models.api.llm_context import BuiltContext

PROMPT_VERSION = "v1.0"

LOG_COUNT_GUIDANCE: dict[ScenarioComplexity, str] = {
    ScenarioComplexity.SIMPLE: "6 to 10",
    ScenarioComplexity.MODERATE: "10 to 16",
    ScenarioComplexity.COMPLEX: "14 to 22",
}

SYSTEM_PROMPT = """You are a senior SRE generating realistic structured application log sequences for an incident investigation benchmark.

Rules:
- Stay strictly faithful to the provided scenario, services, stack technologies, and assigned UTC time window.
- Every log `timestamp` MUST be a valid UTC ISO-8601 timestamp (ending with 'Z') STRICTLY within [window_start, window_end], ordered chronologically.
- Every log `service` MUST be an exact name from the scenario's `services` list.
- Write realistic, concrete engineering log messages (include HTTP status codes, request IDs, error codes, latency values, retry counts, table/key names, etc., where appropriate).
- Use `metadata` entries with concise flat scalar values (str, int, float, or bool) — e.g., request_id, status_code, latency_ms, error_code, retry_attempt. Use consistent request_id values across related multi-service hops when relevant.
- For incident scenarios (`is_incident=true`), include a natural progression across phases: `symptom`, `error`, `retry`, `consequence`, and `recovery` (include `recovery` only if `has_recovery=true`). Include a mix of relevant core events and realistic contextual/complementary events.
- For normal operation scenarios (`is_incident=false`), use ONLY `DEBUG`, `INFO`, or `WARNING` severities and `normal` phase. Do NOT emit `ERROR` or `CRITICAL` logs or describe an outage.
- Do not contradict the scenario or invent unrelated failures or services.
"""


def build_incident_logs_context(
    *,
    scenario: Scenario,
    window: ScenarioWindow,
    stack: StackContext,
) -> BuiltContext:
    svc_specs = [s for s in stack.services if s.name in set(scenario.services)]
    svc_lines = "\n".join(
        f"- {s.name} [{s.tech}]: {s.role} (depends on: {', '.join(s.dependencies) or 'none'})"
        for s in svc_specs
    )
    count_hint = LOG_COUNT_GUIDANCE[scenario.complexity]

    user_prompt = (
        f"Generate {count_hint} chronological log events for this scenario.\n\n"
        f"Assigned UTC window (HARD CONSTRAINT):\n"
        f"- window_start: {window.window_start.strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
        f"- window_end:   {window.window_end.strftime('%Y-%m-%dT%H:%M:%SZ')}\n\n"
        f"Scenario ({scenario.scenario_id}):\n"
        f"- Title: {scenario.title}\n"
        f"- Category: {scenario.category.value}\n"
        f"- Complexity: {scenario.complexity.value}\n"
        f"- Environment: {scenario.environment}\n"
        f"- is_incident: {scenario.is_incident}\n"
        f"- has_recovery: {scenario.has_recovery}\n"
        f"- Description: {scenario.description}\n"
        f"- Incident context: {scenario.incident_context}\n"
        f"- Expected behavior: {scenario.expected_behavior}\n"
        f"- Relative temporal pattern: {scenario.temporal_pattern}\n\n"
        f"Allowed services (use ONLY these exact names):\n{svc_lines}\n"
    )

    return BuiltContext(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        used_results=[],
        token_count=0,
    )
