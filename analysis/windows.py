"""Experimental scoring of consecutive four-second windows, outside the app."""

from dataclasses import dataclass
from math import fsum
from pathlib import Path

import torch

from model.audio.preprocessing import NUM_SAMPLES
from model.config import SAMPLE_RATE, SPOOF_THRESHOLD
from model.errors import InvalidAudioError
from model.inference import Scorer
from model.progress import track

BATCH_SIZE = 16


@dataclass(frozen=True)
class WindowResult:
    """Keep window positions, even when a silent window has no score."""

    scores: list[float | None]
    usable: int
    trailing_seconds: float
    first_score: float | None
    mean_score: float | None
    spoof_votes: int
    tied: bool
    decisions: dict[str, str | None]


def label(score: float | None) -> str | None:
    """Use the same threshold as single-file analysis."""

    if score is None:
        return None
    return "spoofed" if score >= SPOOF_THRESHOLD else "real"


def summarize(scores: list[float | None], trailing: int) -> WindowResult:
    """Average unrounded scores and count votes independently."""

    usable = [score for score in scores if score is not None]
    mean = fsum(usable) / len(usable) if usable else None
    spoofed = sum(score >= SPOOF_THRESHOLD for score in usable)
    real = len(usable) - spoofed
    majority = None
    if real != spoofed:
        majority = "spoofed" if spoofed > real else "real"

    return WindowResult(
        scores=scores,
        usable=len(usable),
        trailing_seconds=trailing / SAMPLE_RATE,
        first_score=scores[0],
        mean_score=mean,
        spoof_votes=spoofed,
        tied=bool(usable) and real == spoofed,
        decisions={
            "first": label(scores[0]),
            "mean": label(mean),
            "majority": majority,
        },
    )


def score_windows(
    scorer: Scorer, path: Path, *, show_progress: bool = False
) -> WindowResult:
    """
    Decode once, pad a short recording once and ignore a longer file's tail.
    """

    waveform = scorer.preprocess.read_mono(path)
    full, remainder = divmod(waveform.shape[1], NUM_SAMPLES)
    count = max(1, full)
    scores: list[float | None] = [None] * count
    indices: list[int] = []
    features: list[torch.Tensor] = []

    # Dataset runs already have a bar for the pair being processed.
    windows = range(count)
    steps = track(windows, "Score windows") if show_progress else windows
    for index in steps:
        start = index * NUM_SAMPLES
        clip = waveform[:, start : start + NUM_SAMPLES]
        try:
            features.append(scorer.prepare(clip))
            indices.append(index)
        except InvalidAudioError:
            # Leave a gap. A later speech segment cannot replace the baseline.
            pass

        # Score the first window on its own for parity with the app.
        if index == 0 or len(features) == BATCH_SIZE or index == count - 1:
            if features:
                batch = scorer.score_features(features)
                for position, score in zip(indices, batch, strict=True):
                    scores[position] = score
                indices.clear()
                features.clear()

    return summarize(scores, remainder if full else 0)
