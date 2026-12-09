"""Load a checkpoint and expose single-file inference as JSON."""

import json
import sys
from pathlib import Path

import torch

from model.config import DEFAULT_CHECKPOINT, environment_path
from model.train_detector import (
    InvalidAudioError,
    RIRSpoofDetector,
    predict_spoof_score,
)


class CheckpointError(RuntimeError):
    """The detector checkpoint could not be loaded."""


def load_detector():
    """Load the configured checkpoint on the CPU for inference."""

    checkpoint = environment_path("RIR_CHECKPOINT", DEFAULT_CHECKPOINT)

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


def main():
    """Print JSON on success; report failures to stderr with an exit code."""

    if len(sys.argv) != 2:
        print("Usage: python -m analysis.analyse <audio_file>", file=sys.stderr)
        return 2

    # The backend maps exit codes 2 and 3 to HTTP 400 and 503.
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
