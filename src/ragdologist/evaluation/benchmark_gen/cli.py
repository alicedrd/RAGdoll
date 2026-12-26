import typer

from ragdologist.evaluation.benchmark_gen.stages import (
    generate_background_logs,
    generate_ground_truths,
    generate_incident_logs,
    generate_queries,
    generate_scenarios,
)

generate_app = typer.Typer(
    help="Run benchmark generation stages.",
    no_args_is_help=True,
)

generate_app.command("scenarios")(generate_scenarios.run)
generate_app.command("incident-logs")(generate_incident_logs.run)
generate_app.command("background-logs")(generate_background_logs.run)
generate_app.command("queries")(generate_queries.run)
generate_app.command("ground-truths")(generate_ground_truths.run)


if __name__ == "__main__":
    generate_app()
