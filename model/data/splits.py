"""Pick the same validation speakers during augmentation and training."""

from collections.abc import Iterable

import numpy as np

from model.data.layout import PairRow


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

    # Older prepared datasets sometimes only identify the speaker.
    owners: dict[str, str] = {}
    for rows in (train, test):
        for row in rows:
            source = row.get("source")
            if not source:
                continue
            speaker = row["speaker"]
            if owners.setdefault(source, speaker) != speaker:
                raise ValueError(
                    f"Source assigned to multiple speakers: {source}"
                )
