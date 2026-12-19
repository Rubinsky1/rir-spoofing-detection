"""Load a trained detector and score individual recordings."""

import math
from pathlib import Path

import torch

from model.architectures import DEFAULT_ARCHITECTURE, build_detector
from model.audio.preprocessing import AudioPreprocessor
from model.checkpoints import load_weights
from model.config import DEFAULT_CHECKPOINT, SPOOF_THRESHOLD, environment_path
from model.errors import InvalidAudioError


def load_detector(
    checkpoint: Path | None = None, architecture: str = DEFAULT_ARCHITECTURE
) -> torch.nn.Module:
    """Load the configured checkpoint on the CPU for inference."""

    if checkpoint is None:
        checkpoint = environment_path("RIR_CHECKPOINT", DEFAULT_CHECKPOINT)

    model = build_detector(architecture)

    load_weights(model, checkpoint)
    model.eval()

    return model


def predict_spoof_score(
    model: torch.nn.Module, audio_path: str | Path, mode: str = "standard"
):
    """Return a score between zeor and one. It is not calibrated."""

    model.eval()
    model_device = next(model.parameters()).device

    # Inference does not need gradients or optimizer state.
    with torch.inference_mode():
        spec = AudioPreprocessor(mode)(audio_path)
        if not torch.isfinite(spec).all() or spec.std().item() == 0:
            raise InvalidAudioError("Audio has no usable spectral variation")

        # Add a batch dimension for the single example.
        logit = model(spec.unsqueeze(0).to(model_device))
        score = torch.sigmoid(logit).item()

    if not math.isfinite(score):
        raise RuntimeError("Detector produced a non-finite score")

    return score


def predict_audio(model: torch.nn.Module, audio_path: str | Path) -> None:
    """Print the prediction for manual terminal-based checks."""

    prob = predict_spoof_score(model, audio_path)
    if prob >= SPOOF_THRESHOLD:
        print(f"Result: POSITIVE (spoofed) | Confidence: {prob * 100:.2f}%")
    else:
        print(f"Result: NEGATIVE (real) | Confidence: {(1 - prob) * 100:.2f}%")
