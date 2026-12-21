"""Read saved VOiCES evaluations and summarize each test condition."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

# Only these four models were trained on the same augmented split.
MODELS = {
    "temporal-cnn-42": "Temporal CNN",
    "cnn-42": "CNN",
    "mlp-42": "MLP",
    "ac-gan-42": "AC-GAN",
}
RUNS = [*MODELS, "cnn-base-42", "demo"]
MODES = ("standard", "short", "leading_silence")
WINDOWED = ("temporal-cnn-42", "cnn-42")


def write_csv(path: Path, rows: list[dict]) -> None:
    """Keep the original precision in the CSVs. Round for display only."""

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify(path: Path, run: str, mode: str, pairs: int) -> dict:
    """Group by pair ID so reordering the CSV cannot change the comparison."""

    scores: dict[str, dict[str, float]] = {"real": {}, "spoofed": {}}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if (row["dataset"], row["checkpoint"], row["mode"]) != (
                "full-noise",
                run,
                mode,
            ):
                raise ValueError(f"Unexpected evaluation in {path}")

            label, key = row["actual"], row["pair_id"]
            score = float(row["spoof_score"])
            if key in scores[label] or not 0 <= score <= 1:
                raise ValueError(f"Bad {label} score for pair {key} in {path}")
            if row["prediction"] != ("spoofed" if score >= 0.5 else "real"):
                raise ValueError(f"Unexpected threshold in {path}")
            scores[label][key] = score

    real, spoof = scores["real"], scores["spoofed"]
    if real.keys() != spoof.keys() or len(real) != pairs:
        raise ValueError(f"Expected {pairs} complete pairs in {path}")

    tn = sum(s < 0.5 for s in real.values())
    tp = sum(s >= 0.5 for s in spoof.values())
    return dict(
        checkpoint=run,
        condition=mode,
        recordings=2 * pairs,
        real_correct=tn,
        false_alarms=pairs - tn,
        spoof_correct=tp,
        misses=pairs - tp,
        accuracy_pct=100 * (tn + tp) / (2 * pairs),
        real_recall_pct=100 * tn / pairs,
        spoof_recall_pct=100 * tp / pairs,
        spoof_ranked_higher_pairs=sum(spoof[k] > real[k] for k in real),
    )


def checkpoint(root: Path, run: str, scores: list[float]) -> dict:
    """Use inspect exports so the report works without PyTorch."""

    weights = root / "checkpoints" / f"{run}.pth"
    info = root / "reports" / f"{run}-info.json"
    training: dict[str, Any] = {}
    if info.exists():
        training = json.loads(info.read_text("utf-8-sig"))["training"] or {}
    elif run != "demo":
        print(f"Missing {info.name}. Leaving metadata blank.", file=sys.stderr)

    accuracy = training.get("validation_balanced_accuracy")
    return dict(
        checkpoint=run,
        sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        selection_dataset=training.get("dataset", "unknown"),
        seed=training.get("seed"),
        best_epoch=training.get("best_epoch"),
        validation_balanced_accuracy_pct=round(100 * accuracy, 8)
        if accuracy is not None
        else None,
        test_mean_pct=round(mean(scores), 8),
    )


def windows(path: Path, run: str, standard: dict) -> list[dict]:
    """Report voting coverage separately because tied votes have no label."""

    data = json.loads(path.read_text("utf-8-sig"))
    n = 2 * data["pairs"]
    methods = data["methods"]
    if (data["name"], data["input"], n) != (
        run,
        "full-noise",
        standard["recordings"],
    ):
        raise ValueError(f"Expected the full window evaluation in {path}")
    for key in ("false_alarms", "misses"):
        if methods["first"][key] != standard[key]:
            raise ValueError(f"First window disagrees with standard in {path}")

    rows = []
    for method in ("first", "mean", "majority"):
        counts = methods[method]
        decided = n - counts["undecided_real"] - counts["undecided_spoofed"]
        correct = counts["correct"]
        if correct + counts["false_alarms"] + counts["misses"] != decided:
            raise ValueError(f"Inconsistent {method} counts in {path}")
        rows.append(
            dict(
                checkpoint=run,
                method=method,
                recordings=n,
                correct=correct,
                false_alarms=counts["false_alarms"],
                misses=counts["misses"],
                undecided_real=counts["undecided_real"],
                undecided_spoofed=counts["undecided_spoofed"],
                correct_pct_all=100 * correct / n,
                coverage_pct=100 * decided / n,
                correct_pct_decided=100 * correct / decided
                if decided
                else None,
            )
        )
    return rows
