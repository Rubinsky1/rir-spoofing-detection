"""Load a trained detector and score individual recordings."""

import math

import torch

from model.config import DEFAULT_CHECKPOINT, environment_path
from model.detector import RIRSpoofDetector
from model.preprocessing import AudioPreprocessor, InvalidAudioError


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


def predict_spoof_score(model, audio_path, mode="standard"):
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


def predict_audio(model, audio_path):
    """Print the prediction for manual terminal-based checks."""

    prob = predict_spoof_score(model, audio_path)
    if prob >= 0.5:
        print(f"Result: POSITIVE (spoofed) | Confidence: {prob * 100:.2f}%")
    else:
        print(f"Result: NEGATIVE (real) | Confidence: {(1 - prob) * 100:.2f}%")
