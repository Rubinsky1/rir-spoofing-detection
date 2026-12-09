"""Evaluate an existing checkpoint on labeled, prepared audio without training."""

import argparse
import csv
from pathlib import Path

from analysis.analyse import load_detector
from model.train_detector import predict_spoof_score


def main():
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

    counts = [[0, 0], [0, 0]]  # actual class, predicted class
    ordered = 0
    rows = []
    for pair in pairs:
        scores = []
        for label, directory, column in (
            (0, "real", "real_file"),
            (1, "spoofed", "spoofed_file"),
        ):
            path = args.dataset / args.split / directory / pair[column]

            score = predict_spoof_score(model, path, mode=args.mode)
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
                    "mode": args.mode,
                }
            )

        ordered += scores[1] > scores[0]

    tn, fp = counts[0]
    fn, tp = counts[1]

    print(f"Pairs: {len(pairs)} | Accuracy: {(tn + tp) / (2 * len(pairs)):.2%}")
    print(f"Real:    {tn} correct, {fp} predicted spoofed")
    print(f"Spoofed: {tp} correct, {fn} predicted real")

    print(f"Spoof score higher than matched real: {ordered}/{len(pairs)}")
    print(
        "Diagnostic only: overlap with checkpoint training/validation "
        "may be unknown."
    )

    if args.csv is not None:
        with args.csv.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
