import typer

from ragdologist.evaluation.cli import app as eval_app

app = typer.Typer(
    name="ragdol",
    help="Ragdologist CLI.",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")


if __name__ == "__main__":
    app()
