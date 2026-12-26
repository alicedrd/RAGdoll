import typer

from ragdologist.evaluation.benchmark_gen.cli import generate_app
from ragdologist.evaluation.benchmark_gen.review import review_app
from ragdologist.evaluation.benchmark_gen.stages import build_dataset

app = typer.Typer(
    help="Evaluation and synthetic benchmark commands.",
    no_args_is_help=True,
)
app.add_typer(generate_app, name="generate")
app.add_typer(review_app, name="review")
app.command("build")(build_dataset.run)


if __name__ == "__main__":
    app()
