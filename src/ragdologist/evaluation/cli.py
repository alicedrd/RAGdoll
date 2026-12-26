import typer

from ragdologist.evaluation.benchmark_gen.cli import generate_app

app = typer.Typer(
    help="Evaluation and synthetic benchmark commands.",
    no_args_is_help=True,
)
app.add_typer(generate_app, name="generate")


if __name__ == "__main__":
    app()
