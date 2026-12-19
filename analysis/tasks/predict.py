"""Score one file and report the fields expected by the app."""

from pathlib import Path
from typing import TypedDict

from torch import nn

from model.config import SPOOF_THRESHOLD
from model.inference import predict_spoof_score


class Prediction(TypedDict):
    """JSON fields for the backend. The score uses a 0-100 scale."""

    filename: str
    sizeBytes: int
    manipulated: bool
    score: float


def analyse(model: nn.Module, path: Path) -> Prediction:
    """Return the file metadata, spoof score and binary prediction."""

    score = predict_spoof_score(model, path)

    return {
        "filename": path.name,
        "sizeBytes": path.stat().st_size,
        "manipulated": score >= SPOOF_THRESHOLD,
        "score": score * 100,
    }
