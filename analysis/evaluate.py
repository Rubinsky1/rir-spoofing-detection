"""Evaluate an existing checkpoint on labeled audio without training."""

import argparse
import csv
from pathlib import Path

from analysis.analyse import load_detector
from model.train_detector import predict_spoof_score


def evaluate_pairs(model, dataset_dir, split, pairs, mode):
    """Evaluate both recordings of each pair and retain their raw scores."""

    counts = [[0, 0], [0, 0]]  # actual class, predicted class
    ordered = 0
    rows = []

    for pair in pairs:
        scores = []
        for label, directory, column in (
            (0, "real", "real_file"),
            (1, "spoofed", "spoofed_file"),
        ):
            path = dataset_dir / split / directory / pair[column]

            score = predict_spoof_score(model, path, mode=mode)
            predicted = int(score >= 0.5)

            counts[label][predicted] += 1
            scores.append(score)
            rows.append(
                {
                    "pair_id": pair["pair_id"],
                    "file": str(path),
                    "actual": directory,
                    "prediction": "spoofed" if predicted else "real",
                    "spoof_score": score,
                    "mode": mode,
                }
            )

        ordered += scores[1] > scores[0]

    return counts, ordered, rows


def print_summary(counts, ordered, pair_count):
    """Report class accuracy and relative ordering of matched scores."""

    tn, fp = counts[0]
    fn, tp = counts[1]

    print(f"Pairs: {pair_count} | Accuracy: {(tn + tp) / (2 * pair_count):.2%}")
    print(f"Real:    {tn} correct, {fp} predicted spoofed")
    print(f"Spoofed: {tp} correct, {fn} predicted real")

    print(f"Spoof score higher than matched real: {ordered}/{pair_count}")
    print(
        "Diagnostic only: overlap with checkpoint training/validation "
        "may be unknown."
    )


def main():
    """Parse evaluation options and optionally write the per-file CSV."""

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--limit", type=int, help="Maximum matched pairs")
    parser.add_argument(
        "--mode",
        choices=("standard", "short", "leading_silence"),
        default="standard",
    )
    parser.add_argument(
        "--csv", type=Path, help="Optional per-file scores (new file)"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    if args.csv is not None and args.csv.exists():
        parser.error(f"CSV already exists: {args.csv}")

    metadata = args.dataset / f"{args.split}_metadata.csv"
    with metadata.open(newline="", encoding="utf-8") as file:
        pairs = list(csv.DictReader(file))[: args.limit]

    if not pairs:
        parser.error("No matched pairs found")

    model = load_detector()
    counts, ordered, rows = evaluate_pairs(
        model, args.dataset, args.split, pairs, args.mode
    )
    print_summary(counts, ordered, len(pairs))

    if args.csv is not None:
        with args.csv.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
