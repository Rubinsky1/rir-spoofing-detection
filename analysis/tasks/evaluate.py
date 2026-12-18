"""Evaluate an existing checkpoint on labeled audio without training."""

import csv
from pathlib import Path

from model.inference import load_detector, predict_spoof_score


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


def evaluate_dataset(
    dataset: Path,
    split: str,
    mode: str,
    limit: int | None,
    csv_path: Path | None,
) -> None:
    """Score the selected pairs and optionally export each file's result."""

    metadata = dataset / f"{split}_metadata.csv"
    with metadata.open(newline="", encoding="utf-8") as file:
        pairs = list(csv.DictReader(file))[:limit]

    if not pairs:
        raise ValueError("No matched pairs found")

    model = load_detector()
    counts, ordered, rows = evaluate_pairs(model, dataset, split, pairs, mode)
    print_summary(counts, ordered, len(pairs))

    if csv_path is not None:
        with csv_path.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
