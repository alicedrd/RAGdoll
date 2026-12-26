import typer

from ragdologist.evaluation.benchmark_gen.cli import generate_app
from ragdologist.evaluation.benchmark_gen.review import review_app

app = typer.Typer(
    help="Evaluation and synthetic benchmark commands.",
    no_args_is_help=True,
)
app.add_typer(generate_app, name="generate")
app.add_typer(review_app, name="review")


if __name__ == "__main__":
    app()
