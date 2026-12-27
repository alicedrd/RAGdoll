import asyncio
from ragdologist.evaluation.progress import configure_rich_logging
from pathlib import Path
from typing import Annotated

import typer

from ragdologist.evaluation.benchmark_gen.cli import generate_app
from ragdologist.evaluation.benchmark_gen.review import review_app
from ragdologist.evaluation.benchmark_gen.stages import build_dataset
from ragdologist.evaluation.benchmark_gen.stages.build_dataset import (
    DEFAULT_RELEASES_DIR,
)

DEFAULT_RESULTS_DIR = Path("evaluation/results")

app = typer.Typer(
    help="Evaluation and synthetic benchmark commands.",
    no_args_is_help=True,
)
app.add_typer(generate_app, name="generate")
app.add_typer(review_app, name="review")
app.command("build")(build_dataset.run)


def _resolve_release_paths(
    release: str,
    split: str,
    releases_dir: Path,
) -> tuple[Path, Path]:
    release_dir = releases_dir / release
    if not release_dir.is_dir():
        raise typer.BadParameter(f"Release directory not found: {release_dir}")

    corpus_path = release_dir / "corpus.jsonl"
    if not corpus_path.is_file():
        raise typer.BadParameter(f"Missing corpus file: {corpus_path}")

    if split == "all":
        golden_path = release_dir / "golden_dataset.jsonl"
    elif split in ("dev", "test"):
        golden_path = release_dir / "splits" / f"{split}.jsonl"
    else:
        raise typer.BadParameter("Invalid split. Choose 'all', 'dev', or 'test'.")

    if not golden_path.is_file():
        raise typer.BadParameter(f"Missing golden dataset file: {golden_path}")

    return corpus_path, golden_path


@app.command("retrieval")
def run_retrieval(
    release: Annotated[
        str,
        typer.Option("--release", "-r", help="Benchmark release version (e.g., v1)."),
    ] = "v1",
    split: Annotated[
        str,
        typer.Option("--split", "-s", help="Dataset split to evaluate (all/dev/test)."),
    ] = "all",
    releases_dir: Annotated[
        Path,
        typer.Option("--releases-dir", help="Root directory containing benchmark releases."),
    ] = DEFAULT_RELEASES_DIR,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output JSON report path."),
    ] = None,
    rrf_k: Annotated[
        int,
        typer.Option("--rrf-k", min=1, help="Reciprocal Rank Fusion constant k."),
    ] = 60,
) -> None:
    """Evaluate BM25, ChromaDB, and RRF retrieval on a benchmark release."""
    from dataclasses import asdict

    from ragdologist.evaluation.eval_utils import save_json_report
    from ragdologist.evaluation.evaluate_logs_retrieval import (
        evaluate_retrieval,
        print_summary,
    )

    corpus_path, golden_path = _resolve_release_paths(release, split, releases_dir)
    out_path = output or (DEFAULT_RESULTS_DIR / f"{release}_{split}_retrieval.json")

    summary = evaluate_retrieval(
        corpus_path=corpus_path,
        golden_dataset_path=golden_path,
        rrf_k=rrf_k,
    )
    print_summary(summary)
    save_json_report(asdict(summary), out_path)
    typer.echo(f"\nSaved retrieval report -> {out_path}")


@app.command("diagnosis")
def run_diagnosis(
    release: Annotated[
        str,
        typer.Option("--release", "-r", help="Benchmark release version (e.g., v1)."),
    ] = "v1",
    split: Annotated[
        str,
        typer.Option("--split", "-s", help="Dataset split to evaluate (all/dev/test)."),
    ] = "all",
    releases_dir: Annotated[
        Path,
        typer.Option("--releases-dir", help="Root directory containing benchmark releases."),
    ] = DEFAULT_RELEASES_DIR,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output JSON report path."),
    ] = None,
    use_agent: Annotated[
        bool | None,
        typer.Option("--use-agent/--no-use-agent", help="Enable or disable agentic RAG."),
    ] = None,
    max_concurrency: Annotated[
        int,
        typer.Option("--max-concurrency", min=1, help="Max concurrent evaluations."),
    ] = 4,
    delay: Annotated[
        float,
        typer.Option("--delay", min=0.0, help="Delay in seconds between requests."),
    ] = 0.0,
    skip_ragas: Annotated[
        bool,
        typer.Option("--skip-ragas", help="Compute only deterministic metrics (no Ragas LLM calls)."),
    ] = False,
    max_queries: Annotated[
        int | None,
        typer.Option("--max-queries", min=1, help="Evaluate only the first N queries (for quick smoke tests)."),
    ] = None,
) -> None:
    """Evaluate Classic RAG or Agentic RAG diagnosis on a benchmark release."""
    from ragdologist.evaluation.evaluate_queries_from_golden import run_golden_eval

    configure_rich_logging()
    corpus_path, golden_path = _resolve_release_paths(release, split, releases_dir)
    mode = "agent" if use_agent else ("rag" if use_agent is False else "default")
    out_path = output or (DEFAULT_RESULTS_DIR / f"{release}_{split}_diagnosis_{mode}.json")

    asyncio.run(
        run_golden_eval(
            corpus_path=corpus_path,
            dataset_path=golden_path,
            output_path=out_path,
            max_concurrency=max_concurrency,
            delay_seconds=delay,
            enable_agent=use_agent,
            skip_ragas=skip_ragas,
            max_queries=max_queries,
        )
    )
    typer.echo(f"\nSaved diagnosis report -> {out_path}")


if __name__ == "__main__":
    app()
