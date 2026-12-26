import typer

from ragdologist.evaluation.benchmark_gen.stages import generate_scenarios

generate_app = typer.Typer(
    help="Run benchmark generation stages.",
    no_args_is_help=True,
)

generate_app.command("scenarios")(generate_scenarios.run)


if __name__ == "__main__":
    generate_app()
