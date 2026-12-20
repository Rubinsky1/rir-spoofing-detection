"""Score one file and report the fields expected by the app."""

from pathlib import Path
from typing import TypedDict

from torch import nn

from model.config import SPOOF_THRESHOLD
from model.inference import Scorer


class Prediction(TypedDict):
    """JSON fields for the backend. The score uses a 0-100 scale."""

    filename: str
    sizeBytes: int
    manipulated: bool
    score: float


def analyse(model: nn.Module, path: Path) -> Prediction:
    """Return the file metadata, spoof score and binary prediction."""

    return predict_file(Scorer(model), path)


def predict_file(scorer: Scorer, path: Path) -> Prediction:
    """Use a shared scorer for single-file and batch predictions."""

    score = scorer.score(path)

    return {
        "filename": path.name,
        "sizeBytes": path.stat().st_size,
        "manipulated": score >= SPOOF_THRESHOLD,
        "score": score * 100,
    }
