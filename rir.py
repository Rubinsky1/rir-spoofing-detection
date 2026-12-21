"""One entry point for the detector, datasets and local web app."""

import json
import sys
import tarfile
from collections.abc import Mapping
from http.client import HTTPException
from pathlib import Path

import click

from model import storage
from model.config import EPOCHS, EVALUATION_MODES, TRAINING_SEED

# Keep --help and status usable without importing PyTorch.
checkpoint_option = click.option(
    "-c", "--checkpoint", default="demo", show_default=True
)
limit_option = click.option(
    "--limit", type=click.IntRange(min=1), help="Maximum pairs per split."
)
seed_option = click.option(
    "--seed",
    type=click.IntRange(0, 2**32 - 1),
    default=TRAINING_SEED,
    show_default=True,
)
name_option = click.option("--name", help="Name for the new dataset.")
save_json = click.option(
    "--save", help="Write JSON under data/reports using this name."
)


def write_json(data: Mapping[str, object], output: Path | None) -> None:
    """Keep terminal output and saved JSON identical on every platform."""

    text = json.dumps(data, indent=2, allow_nan=False)
    if output is None:
        print(text)
    else:
        with output.open("x", encoding="utf-8") as file:
            print(text, file=file)
        print(f"Saved {output}")


@click.group()
def cli() -> None:
    """
    Detect digitally added room acoustics. Use names for items under data/.
    """


@cli.command()
def status() -> None:
    """List local datasets, checkpoints and reports."""

    storage.inventory()


@cli.command()
@click.argument(
    "root",
    type=click.Path(path_type=Path, file_okay=False, exists=True),
    required=False,
)
@click.option("--out", type=click.Path(path_type=Path, file_okay=False))
@click.option("--unseen", type=click.Path(path_type=Path, file_okay=False))
@click.option("--no-plots", is_flag=True, help="Skip the Matplotlib figures.")
def report(
    root: Path | None, out: Path | None, unseen: Path | None, no_plots: bool
) -> None:
    """Render the saved VOiCES results or recalculate from ROOT.

    Pass 'data' to read your own reports/ and checkpoints/ directories."""

    from analysis.report import generate

    try:
        destination = out or (root or storage.DATA) / "report"
        generate(root, destination, not no_plots, unseen)
    except KeyError as exc:
        raise click.ClickException(f"Missing report field {exc}") from exc


@cli.command("fetch-rir")
def fetch_rir() -> None:
    """Get just the demo room impulse from the VOiCES archive."""

    from model.voices.download import fetch_rir as fetch

    fetch()


@cli.command(short_help="Prepare VOiCES, LibriRIR or a local collection.")
@click.argument("source")
@name_option
@limit_option
@click.option(
    "--offset",
    type=click.IntRange(min=0),
    default=0,
    help="First LibriRIR row.",
)
@seed_option
@click.option(
    "--download",
    is_flag=True,
    help="Fetch the full VOiCES devkit if missing (27.5 GiB).",
)
def prepare(
    source: str,
    name: str | None,
    limit: int | None,
    offset: int,
    seed: int,
    download: bool,
) -> None:
    """Prepare voices, libririr (1-25 pairs) or data/raw/SOURCE/pairs.csv."""

    from model.data import prepare as datasets

    datasets.prepare(source, name, limit, offset, seed, download)


@cli.command()
@click.argument("dataset")
@name_option
@seed_option
def augment(dataset: str, name: str | None, seed: int) -> None:
    """Create DATASET-noise with babble, music and TV variants."""

    from model.data import prepare as datasets

    datasets.augment(dataset, name, seed)


@cli.command()
@click.argument("dataset")
@save_json
def audit(dataset: str, save: str | None) -> None:
    """Check pairs and count overlapping sources, speakers and rooms."""

    from model.data.audit import audit_dataset

    output = storage.report(save, "json") if save is not None else None
    write_json(audit_dataset(storage.dataset(dataset)), output)


@cli.command()
@click.argument("dataset")
@click.argument("run")
@click.option("--arch", help="cnn (default), temporal-cnn, mlp or ac-gan.")
@click.option(
    "--epochs", type=click.IntRange(min=1), default=EPOCHS, show_default=True
)
@seed_option
@click.option("--init", help="Start from a checkpoint with a fresh optimizer.")
def train(
    dataset: str,
    run: str,
    arch: str | None,
    epochs: int,
    seed: int,
    init: str | None,
) -> None:
    """Fit on DATASET and save the best validation weights as RUN."""

    from model.training.fit import train_model

    train_model(dataset, run, arch, epochs, seed, init)


@cli.command()
@checkpoint_option
@save_json
def inspect(checkpoint: str, save: str | None) -> None:
    """Check that the weights fit and print the model settings."""

    from model.checkpoints import read_checkpoint

    output = storage.report(save, "json") if save is not None else None
    weights = read_checkpoint(checkpoint)
    weights.build()
    write_json(weights.describe(), output)


@cli.command()
@click.argument(
    "files", nargs=-1, type=click.Path(path_type=Path), required=True
)
@checkpoint_option
def predict(files: tuple[Path, ...], checkpoint: str) -> None:
    """Score one or more files using the first four seconds."""

    from analysis.predict import predict_files
    from model.checkpoints import read_checkpoint
    from model.inference import Scorer

    scorer = Scorer(read_checkpoint(checkpoint).build())
    sys.exit(predict_files(scorer, files))


@cli.command()
@click.argument("dataset")
@checkpoint_option
@limit_option
@click.option(
    "--mode",
    type=click.Choice([*EVALUATION_MODES, "all"]),
    default="standard",
    show_default=True,
)
@click.option(
    "--save", help="Write CSV scores under data/reports using this name."
)
def evaluate(
    dataset: str,
    checkpoint: str,
    limit: int | None,
    mode: str,
    save: str | None,
) -> None:
    """Score test pairs. Use --mode all for all three recording conditions."""

    from analysis.evaluate import evaluate_modes

    evaluate_modes(dataset, checkpoint, mode, limit, save)


@cli.command()
@click.argument("audio", required=False, type=click.Path(path_type=Path))
@click.option("--dataset", help="Compare test pairs instead of a single file.")
@checkpoint_option
@limit_option
@save_json
def windows(
    audio: Path | None,
    dataset: str | None,
    checkpoint: str,
    limit: int | None,
    save: str | None,
) -> None:
    """Compare first-window, mean and majority decisions offline."""

    if (audio is None) == (dataset is None):
        raise click.UsageError("Choose one file or --dataset NAME")
    if limit is not None and dataset is None:
        raise click.UsageError("--limit requires --dataset")

    from analysis.window_report import window_report

    output = storage.report(save, "json") if save is not None else None
    report = window_report(checkpoint, audio, dataset, limit)
    write_json(report, output)


@cli.command("apply-rir")
@click.argument("audio", type=click.Path(path_type=Path))
@click.argument("name")
def apply_rir(audio: Path, name: str) -> None:
    """Add the demo impulse and save data/reports/NAME.wav."""

    from analysis.apply_rir import apply_rir as convolve

    output = storage.report(name, "wav")
    wav = convolve(audio)
    with output.open("xb") as file:
        file.write(wav)
    print(f"Saved {output}")


@cli.command()
@checkpoint_option
@click.option(
    "--port", type=click.IntRange(1, 65535), default=3001, show_default=True
)
def serve(checkpoint: str, port: int) -> None:
    """Serve the built web app and its local API."""

    from backend.server import serve as start

    start(checkpoint, port)


if __name__ == "__main__":
    try:
        cli()
    except (
        OSError,
        ValueError,
        RuntimeError,
        tarfile.TarError,
        HTTPException,
        EOFError,
    ) as exc:
        sys.exit(f"Error: {exc}")
