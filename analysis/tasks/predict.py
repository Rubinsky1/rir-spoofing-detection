"""Score one file and report the fields expected by the app."""

from pathlib import Path

from torch import nn

from model.inference import predict_spoof_score


def analyse(
    model: nn.Module, path: Path
) -> dict[str, str | int | bool | float]:
    """Return the file metadata, spoof score and binary prediction."""

    score = predict_spoof_score(model, path)

    return {
        "filename": path.name,
        "sizeBytes": path.stat().st_size,
        "manipulated": score >= 0.5,
        "score": score * 100,
    }
