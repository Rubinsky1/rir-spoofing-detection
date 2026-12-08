import json
import os
import sys
from pathlib import Path

import torch

from model.train_detector import (
    InvalidAudioError,
    RIRSpoofDetector,
    predict_spoof_score,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "model" / "rir_spoof_detector.pth"


class CheckpointError(RuntimeError):
    """The detector checkpoint could not be loaded."""


def load_detector():
    checkpoint = Path(os.environ.get("RIR_CHECKPOINT", str(DEFAULT_CHECKPOINT)))
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint

    model = RIRSpoofDetector()

    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    except Exception as exc:
        raise CheckpointError(
            f"Cannot load checkpoint {checkpoint}: {exc}"
        ) from exc

    model.eval()

    return model


def analyse(path):
    model = load_detector()

    score = predict_spoof_score(model, path)

    return {
        "filename": os.path.basename(path),
        "sizeBytes": os.path.getsize(path),
        "manipulated": score >= 0.5,
        "score": score * 100,
    }


def main():
    if len(sys.argv) != 2:
        print("Usage: python -m analysis.analyse <audio_file>", file=sys.stderr)
        return 2

    try:
        print(json.dumps(analyse(sys.argv[1]), allow_nan=False))
    except InvalidAudioError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except CheckpointError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
