import logging

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

# Shared console so logs scroll cleanly above the pinned progress bar.
shared_console = Console()


def configure_rich_logging(level: int = logging.INFO) -> None:
    """Configure root logging with RichHandler bound to the shared CLI console."""
    handler = RichHandler(
        console=shared_console,
        show_path=False,
        rich_tracebacks=False,
    )
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[handler],
        force=True,
    )


def make_progress() -> Progress:
    """Create a consistent Rich progress bar bound to the shared CLI console."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=shared_console,
    )
