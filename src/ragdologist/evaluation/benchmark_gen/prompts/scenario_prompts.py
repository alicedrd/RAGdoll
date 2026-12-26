from ragdologist.evaluation.benchmark_gen.models import ScenarioCategory, ScenarioComplexity, StackContext
from ragdologist.models.api.llm_context import BuiltContext

PROMPT_VERSION = "v1.2"

SYSTEM_PROMPT = """You are a senior Site Reliability Engineer (SRE) designing realistic technical scenarios for an incident investigation benchmark.

Your scenarios will later be used to synthesize realistic application logs, investigation questions, and evidence-grounded evaluations.

Rules:
- Be concrete, technically coherent, and realistic (modern distributed microservices, databases, queues, gateways, auth, CI/CD, DNS, TLS, rate limits, config, etc.).
- Name realistic services using concise kebab-case identifiers (e.g., payment-gateway, orders-svc, auth-api, inventory-db).
- Keep the scenario self-contained and internally consistent: timeline, root cause or normal behavior, affected services, and expected behavior must agree.
- For normal_operation scenarios, set is_incident=false and describe benign, realistic operational activity (e.g., routine rotation, healthy retry, harmless warning, maintenance job) that does NOT represent an actual incident.
- For incident scenarios, set is_incident=true and clearly describe initial symptoms, progression, retries or propagation, and whether recovery occurred.
- Do not invent absolute dates or clock times (e.g., "14:22 UTC", "2026-12-18") anywhere in the scenario. In `temporal_pattern` and `incident_context`, describe only relative timing, phase progression, and approximate durations (e.g., "sudden onset after deploy, sustained errors for ~15 minutes, gradual recovery over 5 minutes").
- Do not copy generic textbook definitions; write grounded, specific engineering context.
"""


def _format_stack_context(stack: StackContext) -> str:
    lines = [
        f"Application stack: {stack.name} (v{stack.version})",
        f"Description: {stack.description}",
        f"Environments: {', '.join(stack.environments)}",
        "Services (use ONLY exact names from this list):",
    ]
    for svc in stack.services:
        deps = ", ".join(svc.dependencies) if svc.dependencies else "none"
        lines.append(f"- {svc.name} [{svc.tech}]: {svc.role} (depends on: {deps})")
    return "\n".join(lines)


def build_scenario_context(
    *,
    stack: StackContext,
    category: ScenarioCategory,
    complexity: ScenarioComplexity,
    environment: str,
    existing_titles: list[str] | None = None,
) -> BuiltContext:
    avoid_block = ""
    if existing_titles:
        titles_list = "\n".join(f"- {title}" for title in existing_titles)
        avoid_block = (
            "\n\nExisting scenario titles (generate something clearly distinct from all of these):\n"
            f"{titles_list}"
        )

    stack_block = _format_stack_context(stack)

    user_prompt = (
        f"{stack_block}\n\n"
        "Generate ONE realistic technical scenario on this application stack matching these specifications:\n"
        f"- Category: {category.value}\n"
        f"- Complexity: {complexity.value}\n"
        f"- Environment: {environment}\n"
        "\n"
        "Ensure:\n"
        "- Every service in `services` MUST be an exact name from the stack service list above.\n"
        "- Respect the declared service dependencies when describing propagation.\n"
        "- For multi_service_failure, include at least 2 interacting services with clear propagation.\n"
        "- For configuration_issue, involve a realistic misconfiguration, missing variable, bad flag, secret/key mismatch, or wrong endpoint.\n"
        "- For service_degradation, focus on latency, throttling, queue buildup, partial errors, or resource pressure.\n"
        "- For application_incident, describe a concrete application failure or crash.\n"
        "- For normal_operation, set is_incident=false and describe normal operational activity with no real incident."
        f"{avoid_block}"
    )

    return BuiltContext(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        used_results=[],
        token_count=0,
    )
