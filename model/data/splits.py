"""Pick the same validation speakers during augmentation and training."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from model.data.layout import CLEAN, DatasetSplit, PairRow


def validation_speakers(speakers: Iterable[str], seed: int = 42) -> set[str]:
    """Select roughly one fifth of the speakers for validation."""

    speakers = sorted(set(str(speaker) for speaker in speakers))
    if len(speakers) < 2:
        raise ValueError(
            "At least two speakers are needed for training and validation."
        )

    shuffled = np.random.default_rng(seed).permutation(speakers)
    return set(shuffled[: max(1, len(speakers) // 5)])


def check_groups(train: list[PairRow], test: list[PairRow]) -> None:
    """Keep speakers and all variants of a source together."""

    if {row["speaker"] for row in train} & {row["speaker"] for row in test}:
        raise ValueError("Training and test speakers overlap")

    owners: dict[str, str] = {}
    for rows in (train, test):
        for row in rows:
            source = row["source"]
            speaker = row["speaker"]
            if owners.setdefault(source, speaker) != speaker:
                raise ValueError(
                    f"Source assigned to multiple speakers: {source}"
                )


def load_splits(root: Path) -> dict[str, list[PairRow]]:
    """Use one speaker assignment for the audit and all validation modes."""

    train = DatasetSplit(root, "train")
    test = DatasetSplit(root, "test")
    testing = test.read_pairs()
    if any(
        row.get("noise_partition") not in (None, "", "test") for row in testing
    ):
        raise ValueError("Test noise must come from the test partition")

    if not train.metadata.exists():
        if (root / "train").exists():
            raise ValueError(f"Missing training metadata: {train.metadata}")
        check_groups([], testing)
        return {"test": testing}

    rows = train.read_pairs("room", "mic")
    if any(row.get("comparison") == CLEAN for row in [*rows, *testing]):
        raise ValueError("Clean vs convolved pairs are for diagnostics only")
    check_groups(rows, testing)
    held_out = validation_speakers(row["speaker"] for row in rows)
    splits: dict[str, list[PairRow]] = {
        "train": [],
        "validation": [],
        "test": testing,
    }
    for row in rows:
        group = "validation" if row["speaker"] in held_out else "train"
        if row.get("noise_partition") not in (None, "", group):
            raise ValueError("Noise partition does not match speaker split")
        splits[group].append(row)
    return splits
