"""Show progress on the terminal without mixing it into JSON or CSV output."""

import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager

import click


def track[T](items: Iterable[T], label: str) -> Iterator[T]:
    """
    Count completed items without reading ahead or buffering a data loader.
    """

    if not sys.stderr.isatty():
        yield from items
        return

    with click.progressbar(
        items,
        label=label,
        file=sys.stderr,
        width=20,
        show_pos=True,
        show_percent=True,
    ) as bar:
        yield from bar


# FIXME: Check deprecation warning
@contextmanager
def byte_progress(
    label: str, total: int, start: int = 0
) -> Iterator[Callable[[int], None]]:
    """Count compressed bytes. A resumed download includes the saved prefix."""

    gib = 1024**3

    def amount(position: int | None) -> str:
        return f"{(position or 0) / gib:.2f}/{total / gib:.2f} GiB"

    with click.progressbar(
        length=total,
        label=label,
        file=sys.stderr,
        width=20,
        item_show_func=amount,
        # Previously downloaded bytes would skew the time estimate.
        show_eta=start == 0,
    ) as bar:

        def report(position: int) -> None:
            if not sys.stderr.isatty() and position // gib > bar.pos // gib:
                click.echo(f"{label}: {amount(position)}", err=True)
            bar.update(position - bar.pos, position)

        report(start)
        yield report
