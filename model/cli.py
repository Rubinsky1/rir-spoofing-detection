"""Command-line options for preparing recordings and training a detector."""

import argparse
import json
import sys
from pathlib import Path

from model.architectures import ARCHITECTURES
from model.config import (
    DATASET_DIR,
    EPOCHS,
    TRAINING_SEED,
    VOICES_DIR,
    environment_path,
)


def build_parser() -> argparse.ArgumentParser:
    """Describe the available data preparation and training commands."""

    parser = argparse.ArgumentParser(
        prog="python -m model", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Build matched VOiCES pairs")
    prepare.add_argument("--output-dir", type=Path, default=DATASET_DIR)
    prepare.add_argument(
        "--limit-per-split", type=int, help="Maximum pairs per split"
    )

    pairs = commands.add_parser(
        "import-pairs", help="Import matched WAV or FLAC files from a CSV"
    )
    pairs.add_argument("manifest", type=Path)
    pairs.add_argument("--output-dir", type=Path, required=True)
    pairs.add_argument(
        "--test-only",
        action="store_true",
        help="Evaluate external pairs without creating training data",
    )

    sample = commands.add_parser(
        "sample-libririr",
        help="Download a small LibriRIR-100 validation sample",
    )
    sample.add_argument("--output-dir", type=Path, required=True)
    sample.add_argument(
        "--limit", type=int, default=10, help="Pairs to fetch (1-25)"
    )
    sample.add_argument(
        "--offset", type=int, default=0, help="First row, starting at zero"
    )

    augment = commands.add_parser(
        "augment", help="Mix in matched background noise"
    )
    augment.add_argument("--input-dir", type=Path, required=True)
    augment.add_argument("--output-dir", type=Path, required=True)

    for command in (prepare, augment):
        command.add_argument(
            "--voices-dir",
            type=Path,
            default=environment_path("VOICES_DIR", VOICES_DIR),
            help="Extracted devkit directory (defaults to VOICES_DIR)",
        )
        command.add_argument("--seed", type=int, default=42)

    audit = commands.add_parser(
        "audit",
        help="Check a prepared dataset and report group overlap as JSON",
    )
    audit.add_argument("dataset", type=Path)

    train = commands.add_parser(
        "train", help="Train and save the best validation checkpoint"
    )
    train.add_argument(
        "--architecture",
        choices=ARCHITECTURES,
        help="Defaults to cnn or the architecture of --init-weights",
    )
    train.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    train.add_argument("--epochs", type=int, default=EPOCHS)
    train.add_argument(
        "--seed",
        type=int,
        default=TRAINING_SEED,
        help="Seed for model initialization and training order (default 42)",
    )
    train.add_argument(
        "--validation-only",
        action="store_true",
        help="Save the best validation checkpoint without scoring test audio",
    )
    train.add_argument(
        "--output", type=Path, required=True, help="New checkpoint file"
    )
    train.add_argument(
        "--init-weights", type=Path, help="Optional starting checkpoint"
    )

    return parser


def run(args: argparse.Namespace) -> None:
    """Load only the selected task to keep command help fast."""

    if args.command == "prepare":
        from model.voices.prepare import prepare_dataset

        prepare_dataset(
            args.voices_dir, args.output_dir, args.limit_per_split, args.seed
        )
    elif args.command == "import-pairs":
        from model.data.manifest import import_pairs

        import_pairs(args.manifest, args.output_dir, test_only=args.test_only)
    elif args.command == "sample-libririr":
        from model.data.libririr import sample_libririr

        sample_libririr(args.output_dir, args.limit, args.offset)
    elif args.command == "augment":
        from model.voices.augment import build_broad_dataset

        build_broad_dataset(
            args.input_dir,
            args.voices_dir,
            args.output_dir,
            args.seed,
        )
    elif args.command == "audit":
        from model.data.audit import audit_dataset

        print(json.dumps(audit_dataset(args.dataset), indent=2))
    elif args.command == "train":
        from model.training.fit import train_model

        train_model(
            dataset_dir=args.dataset_dir,
            architecture=args.architecture,
            epochs=args.epochs,
            output=args.output,
            initial_weights=args.init_weights,
            seed=args.seed,
            validation_only=args.validation_only,
        )


def main(argv: list[str] | None = None) -> int:
    """Check user input before reading audio or starting a training run."""

    parser = build_parser()
    args = parser.parse_args(argv)

    if (
        args.command == "prepare"
        and args.limit_per_split is not None
        and args.limit_per_split < 1
    ):
        parser.error("--limit-per-split must be positive")
    if (
        args.command in ("prepare", "augment", "import-pairs")
        and args.output_dir.exists()
    ):
        parser.error(f"Output already exists: {args.output_dir}")
    if args.command == "train" and args.epochs < 1:
        parser.error("--epochs must be positive")

    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        return 1

    return 0
