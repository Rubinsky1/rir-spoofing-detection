"""Load a checkpoint and expose single-file inference as JSON."""

from pathlib import Path

from model.inference import load_detector, predict_spoof_score


def analyse(path: Path) -> dict[str, str | int | bool | float]:
    """Return the file metadata, spoof score and binary prediction."""

    path = Path(path)
    model = load_detector()

    score = predict_spoof_score(model, path)

    return {
        "filename": path.name,
        "sizeBytes": path.stat().st_size,
        "manipulated": score >= 0.5,
        "score": score * 100,
    }
