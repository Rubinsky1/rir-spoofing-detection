"""Evaluate an existing checkpoint on labeled audio without training."""

import csv
from dataclasses import dataclass, field
from pathlib import Path

from model import storage
from model.checkpoints import read_checkpoint
from model.config import EVALUATION_MODES, SPOOF_THRESHOLD
from model.data.layout import CLEAN, DatasetSplit
from model.inference import Scorer
from model.progress import track


@dataclass
class Evaluation:
    """Keep the per-file scores alongside the counts used in the summary."""

    real_correct: int = 0
    spoofed_correct: int = 0
    ordered: int = 0
    rows: list[dict[str, str | float]] = field(default_factory=list)

    def print_summary(self) -> None:
        """Show the class errors and how often the spoof scores higher."""

        pairs = len(self.rows) // 2
        if self.rows[0]["actual"] == "clean":
            print(f"Clean vs digitally convolved speech | {pairs} pairs")
            print(f"Clean below threshold: {self.real_correct}/{pairs}")
            print(
                f"Convolved at or above threshold: "
                f"{self.spoofed_correct}/{pairs}"
            )
            print(f"Convolved scored higher: {self.ordered}/{pairs}")
            print("There is no matched physical room recording.")
            return

        accuracy = (self.real_correct + self.spoofed_correct) / len(self.rows)
        print(f"Pairs: {pairs} | Accuracy: {accuracy:.2%}")
        print(
            f"Real:    {self.real_correct} correct, "
            f"{pairs - self.real_correct} predicted spoofed"
        )
        print(
            f"Spoofed: {self.spoofed_correct} correct, "
            f"{pairs - self.spoofed_correct} predicted real"
        )
        print(f"Spoof score higher than matched real: {self.ordered}/{pairs}")
        print(
            "Diagnostic only: overlap with checkpoint training/validation "
            "may be unknown."
        )

    def save_csv(self, path: Path) -> None:
        """Create a fresh CSV, preserving the original column order."""

        with path.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)


def evaluate_dataset(
    scorer: Scorer,
    dataset: Path,
    limit: int | None,
    csv_path: Path | None,
    checkpoint: str,
) -> None:
    """Score each test pair in CSV order under one recording condition."""

    source = DatasetSplit(dataset, "test")
    pairs = source.read_pairs()[:limit]
    result = Evaluation()
    low, high = (
        ("clean", "convolved")
        if pairs[0].get("comparison") == CLEAN
        else ("real", "spoofed")
    )
    for pair in track(pairs, f"Evaluate {scorer.preprocess.mode}"):
        real = source.real / pair["real_file"]
        spoofed = source.spoofed / pair["spoofed_file"]
        real_score = scorer.score(real)
        spoof_score = scorer.score(spoofed)

        result.real_correct += real_score < SPOOF_THRESHOLD
        result.spoofed_correct += spoof_score >= SPOOF_THRESHOLD
        # A spoof can score higher even when both pass the threshold.
        result.ordered += spoof_score > real_score

        for path, score, label in (
            (real, real_score, low),
            (spoofed, spoof_score, high),
        ):
            result.rows.append(
                {
                    "pair_id": pair["pair_id"],
                    "file": path.relative_to(dataset).as_posix(),
                    "dataset": dataset.name,
                    "checkpoint": checkpoint,
                    "source": pair["source"],
                    "actual": label,
                    "prediction": high if score >= SPOOF_THRESHOLD else low,
                    "spoof_score": score,
                    "mode": scorer.preprocess.mode,
                }
            )

    result.print_summary()
    if csv_path is not None:
        result.save_csv(csv_path)


def evaluate_modes(
    dataset: str,
    checkpoint: str,
    mode: str,
    limit: int | None,
    save: str | None,
) -> None:
    """Load once and check report names before starting a long comparison."""

    root = storage.dataset(dataset)
    model = read_checkpoint(checkpoint).build()
    modes = EVALUATION_MODES if mode == "all" else (mode,)
    reports = {}
    if save is not None:
        for condition in modes:
            suffix = f"-{condition}" if mode == "all" else ""
            reports[condition] = storage.report(
                storage.name(save) + suffix, "csv"
            )
    for condition in modes:
        print(f"{dataset} / {checkpoint} / {condition}")
        evaluate_dataset(
            Scorer(model, condition),
            root,
            limit,
            reports.get(condition),
            checkpoint,
        )
