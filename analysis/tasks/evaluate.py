"""Evaluate an existing checkpoint on labeled audio without training."""

import csv
from dataclasses import dataclass, field
from pathlib import Path

from torch import nn

from model.config import SPOOF_THRESHOLD
from model.data.layout import CLEAN, DatasetSplit, PairRow
from model.inference import predict_spoof_score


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
            print("This comparison has not matched physical room capture.")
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


def evaluate_pairs(
    model: nn.Module, source: DatasetSplit, pairs: list[PairRow], mode: str
) -> Evaluation:
    """Score both recordings of each pair in the order given by the CSV."""

    if not pairs:
        raise ValueError("No matched pairs found")

    result = Evaluation()
    for pair in pairs:
        real = source.real / pair["real_file"]
        spoofed = source.spoofed / pair["spoofed_file"]
        real_score = predict_spoof_score(model, real, mode)
        spoof_score = predict_spoof_score(model, spoofed, mode)

        result.real_correct += real_score < SPOOF_THRESHOLD
        result.spoofed_correct += spoof_score >= SPOOF_THRESHOLD
        # A spoof can score higher even when both pass the threshold.
        result.ordered += spoof_score > real_score

        low, high = (
            ("clean", "convolved")
            if pair.get("comparison") == CLEAN
            else ("real", "spoofed")
        )
        for path, score, label in (
            (real, real_score, low),
            (spoofed, spoof_score, high),
        ):
            result.rows.append(
                {
                    "pair_id": pair["pair_id"],
                    "file": str(path),
                    "actual": label,
                    "prediction": high if score >= SPOOF_THRESHOLD else low,
                    "spoof_score": score,
                    "mode": mode,
                }
            )

    return result


def evaluate_dataset(
    model: nn.Module,
    dataset: Path,
    split: str = "test",
    mode: str = "standard",
    limit: int | None = None,
    csv_path: Path | None = None,
) -> None:
    """Score the selected pairs and optionally export each file's result."""

    source = DatasetSplit(dataset, split)
    pairs = source.read_pairs("pair_id")[:limit]

    result = evaluate_pairs(model, source, pairs, mode)
    result.print_summary()
    if csv_path is not None:
        result.save_csv(csv_path)
