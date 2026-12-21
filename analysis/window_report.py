"""Compare three decisions on matched recordings from the test split."""

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from analysis.windows import score_windows
from model import storage
from model.checkpoints import read_checkpoint
from model.data.layout import CLEAN, DatasetSplit
from model.inference import Scorer
from model.progress import track


@dataclass
class Counts:
    """Keep abstentions visible when some methods cannot make a decision."""

    false_alarms: int = 0
    misses: int = 0
    undecided_real: int = 0
    undecided_spoofed: int = 0
    correct: int = 0

    def add(self, actual: str, decision: str | None) -> None:
        """Count each recording once, regardless of its length."""

        if actual == decision:
            self.correct += 1
        elif actual == "real":
            if decision is None:
                self.undecided_real += 1
            else:
                self.false_alarms += 1
        elif decision is None:
            self.undecided_spoofed += 1
        else:
            self.misses += 1

    def diagnostic(self) -> dict[str, int]:
        """Keep threshold decisions separate from physical recording errors."""

        return {
            "correct": self.correct,
            "clean_at_or_above_threshold": self.false_alarms,
            "convolved_below_threshold": self.misses,
            "undecided_clean": self.undecided_real,
            "undecided_convolved": self.undecided_spoofed,
        }


def compare_windows(
    scorer: Scorer, dataset: Path, limit: int | None
) -> dict[str, object]:
    """Pair-level details allow a review of ties, silence and partial tails."""

    split = DatasetSplit(dataset, "test")
    pairs = split.read_pairs()[:limit]
    counts = {method: Counts() for method in ("first", "mean", "majority")}
    recordings = []
    diagnostic = pairs[0].get("comparison") == CLEAN
    labels = {"real": "clean", "spoofed": "convolved"} if diagnostic else {}

    for row in track(pairs, "Compare window decisions"):
        for actual, path in (
            ("real", split.real / row["real_file"]),
            ("spoofed", split.spoofed / row["spoofed_file"]),
        ):
            start = perf_counter()
            result = score_windows(scorer, path)
            elapsed = perf_counter() - start
            for method, decision in result.decisions.items():
                counts[method].add(actual, decision)
            details = asdict(result)
            if diagnostic:
                details["decisions"] = {
                    method: labels[decision] if decision else None
                    for method, decision in result.decisions.items()
                }
            recordings.append(
                {
                    "pair_id": row["pair_id"],
                    "file": path.name,
                    "actual": labels.get(actual, actual),
                    "elapsed_seconds": elapsed,
                    **details,
                }
            )

    if diagnostic:
        return {
            "comparison": CLEAN,
            "warning": "No matched physical room capture.",
            "pairs": len(pairs),
            "methods": {
                method: value.diagnostic() for method, value in counts.items()
            },
            "recordings": recordings,
        }

    return {
        "pairs": len(pairs),
        "methods": {method: asdict(value) for method, value in counts.items()},
        "recordings": recordings,
    }


def window_report(
    checkpoint: str, audio: Path | None, dataset: str | None, limit: int | None
) -> dict[str, object]:
    """Describe the exact model used to compare one file or a test split."""

    weights = read_checkpoint(checkpoint)
    scorer = Scorer(weights.build())
    if dataset is not None:
        result = compare_windows(scorer, storage.dataset(dataset), limit)
    else:
        assert audio is not None
        result = asdict(score_windows(scorer, audio, show_progress=True))
    return {
        "name": checkpoint,
        "checkpoint": weights.describe(),
        "input": dataset or str(audio),
        **result,
    }
