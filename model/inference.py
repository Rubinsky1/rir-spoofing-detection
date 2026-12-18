"""Load a trained detector and score individual recordings."""

import math
from pathlib import Path

import torch

from model.architectures import DEFAULT_ARCHITECTURE, build_detector
from model.audio.preprocessing import AudioPreprocessor
from model.config import DEFAULT_CHECKPOINT, environment_path
from model.errors import CheckpointError, InvalidAudioError


def load_detector(
    checkpoint: Path | None = None, architecture: str = DEFAULT_ARCHITECTURE
) -> torch.nn.Module:
    """Load the configured checkpoint on the CPU for inference."""

    if checkpoint is None:
        checkpoint = environment_path("RIR_CHECKPOINT", DEFAULT_CHECKPOINT)

    model = build_detector(architecture)

    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    except Exception as exc:
        raise CheckpointError(
            f"Cannot load checkpoint {checkpoint}: {exc}"
        ) from exc

    model.eval()

    return model


def predict_spoof_score(
    model: torch.nn.Module, audio_path: str | Path, mode: str = "standard"
):
    """
    Return the sigmoid spoof score in [0, 1], not a calibrated probability.
    """

    model.eval()
    model_device = next(model.parameters()).device

    # Inference does not need gradients or optimizer state.
    with torch.inference_mode():
        spec = AudioPreprocessor(mode)(audio_path)
        if not torch.isfinite(spec).all() or spec.std().item() == 0:
            raise InvalidAudioError("Audio has no usable spectral variation")

        logit = model(spec.unsqueeze(0).to(model_device))
        score = torch.sigmoid(logit).item()

    if not math.isfinite(score):
        raise RuntimeError("Detector produced a non-finite score")

    return score


def predict_audio(model: torch.nn.Module, audio_path: str | Path) -> None:
    """Print the prediction for manual terminal-based checks."""

    prob = predict_spoof_score(model, audio_path)
    if prob >= 0.5:
        print(f"Result: POSITIVE (spoofed) | Confidence: {prob * 100:.2f}%")
    else:
        print(f"Result: NEGATIVE (real) | Confidence: {(1 - prob) * 100:.2f}%")
