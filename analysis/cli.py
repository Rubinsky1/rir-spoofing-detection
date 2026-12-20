"""Score audio, evaluate a checkpoint or apply a measured room response."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from model.architectures import ARCHITECTURES
from model.config import EVALUATION_MODES, VOICES_DIR, environment_path
from model.errors import CheckpointError, InvalidAudioError


def build_parser() -> argparse.ArgumentParser:
    """Define the inputs for each operation on recordings."""

    parser = argparse.ArgumentParser(
        prog="python -m analysis", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)

    predict = commands.add_parser(
        "predict", help="Print one recording's score as JSON"
    )
    predict.add_argument("audio", type=Path)

    batch = commands.add_parser(
        "batch",
        help="Score several recordings and print one JSON line per file",
    )
    batch.add_argument("files", nargs="*", type=Path)
    batch.add_argument(
        "--stdin",
        action="store_true",
        help="Read one JSON path string per line",
    )

    evaluate = commands.add_parser(
        "evaluate", help="Score matched real and spoofed pairs"
    )
    evaluate.add_argument("dataset", type=Path)
    evaluate.add_argument("--split", choices=("train", "test"), default="test")
    evaluate.add_argument("--limit", type=int, help="Maximum matched pairs")
    evaluate.add_argument(
        "--mode", choices=EVALUATION_MODES, default="standard"
    )
    evaluate.add_argument(
        "--csv", type=Path, help="New CSV for per-file scores"
    )

    windows = commands.add_parser(
        "windows",
        help="Experiment with four-second windows on a file or test split",
    )
    inputs = windows.add_mutually_exclusive_group(required=True)
    inputs.add_argument("audio", nargs="?", type=Path)
    inputs.add_argument("--dataset", type=Path, help="Prepared dataset root")
    windows.add_argument("--limit", type=int, help="Maximum test pairs")
    windows.add_argument(
        "--output", type=Path, help="New JSON file (default stdout)"
    )

    inspect = commands.add_parser(
        "inspect", help="Validate the checkpoint and print its settings as JSON"
    )

    for command in (predict, batch, evaluate, inspect, windows):
        command.add_argument(
            "--architecture",
            choices=ARCHITECTURES,
            help="Check the saved architecture or specify one for plain weights",
        )
        command.add_argument(
            "--checkpoint",
            type=Path,
            help="Override RIR_CHECKPOINT for this run",
        )

    rir = commands.add_parser(
        "apply-rir", help="Add room 1, microphone 1 from VOiCES"
    )
    rir.add_argument(
        "--voices-dir",
        type=Path,
        default=environment_path("VOICES_DIR", VOICES_DIR),
        help="Extracted devkit directory (default to VOICES_DIR)",
    )
    rir.add_argument("audio", type=Path)
    rir.add_argument("output", type=Path, help="New output WAV")

    return parser


def write_json(data: dict[str, object], output: Path | None) -> None:
    """Print to stdout or create a new report without overwriting a run."""

    text = json.dumps(data, indent=2, allow_nan=False)
    if output is None:
        print(text)
    else:
        with output.open("x", encoding="utf-8") as file:
            print(text, file=file)


def run_windows(args: argparse.Namespace) -> None:
    """Use one checkpoint for the entire recording or dataset."""

    from analysis.tasks.window_report import compare_windows
    from analysis.tasks.windows import score_windows
    from model.checkpoints import read_checkpoint
    from model.inference import Scorer

    checkpoint = read_checkpoint(args.checkpoint, args.architecture)
    scorer = Scorer(checkpoint.build())
    if args.dataset is None:
        result = asdict(score_windows(scorer, args.audio))
    else:
        result = compare_windows(scorer, args.dataset, args.limit)
    write_json({"checkpoint": checkpoint.describe(), **result}, args.output)


def run(args: argparse.Namespace) -> int:
    """Load only the selected task. Adding a room response needs no detector."""

    if args.command == "apply-rir":
        from analysis.tasks.apply_rir import manipulate

        manipulate(args.audio, args.output, args.voices_dir)
        return 0

    if args.command == "windows":
        run_windows(args)
        return 0

    if args.command == "inspect":
        from model.checkpoints import read_checkpoint

        checkpoint = read_checkpoint(args.checkpoint, args.architecture)
        # A readable header alone cannot tell us whether the weights fit.
        checkpoint.build()
        info = checkpoint.metadata()
        info["settings_source"] = (
            "checkpoint" if checkpoint.training else "assumed for plain weights"
        )
        print(json.dumps(info, indent=2, allow_nan=False))
        return 0

    from model.inference import load_detector

    model = load_detector(args.checkpoint, args.architecture)
    if args.command == "predict":
        from analysis.tasks.predict import analyse

        # The backend reads the entire output as a single JSON object.
        print(json.dumps(analyse(model, args.audio), allow_nan=False))
    elif args.command == "batch":
        from analysis.tasks.batch import score_files, stdin_paths

        return score_files(model, stdin_paths() if args.stdin else args.files)
    elif args.command == "evaluate":
        from analysis.tasks.evaluate import evaluate_dataset

        evaluate_dataset(
            model, args.dataset, args.split, args.mode, args.limit, args.csv
        )

    return 0


def main(argv: list[str] | None = None) -> int:
    """Send errors to stderr and keep the exit codes used by the backend."""

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "batch" and bool(args.files) == args.stdin:
        parser.error("Provide either audio paths or --stdin")
    if (
        args.command == "windows"
        and args.dataset is None
        and args.limit is not None
    ):
        parser.error("--limit requires --dataset")
    if args.command in ("evaluate", "windows"):
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        if args.csv is not None and args.csv.exists():
            parser.error(f"CSV already exists: {args.csv}")
    if args.command in ("apply-rir", "windows") and args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    try:
        return run(args)
    except InvalidAudioError as exc:
        print(exc, file=sys.stderr)
        return 2  # Bad recording (HTTP 400).
    except CheckpointError as exc:
        print(exc, file=sys.stderr)
        return 3  # Unavailable model (HTTP 503).
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        return 1
