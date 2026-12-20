"""Load a trained detector and score individual recordings."""

from pathlib import Path

import torch

from model.audio.preprocessing import AudioPreprocessor
from model.checkpoints import read_checkpoint
from model.config import SPOOF_THRESHOLD
from model.errors import InvalidAudioError


def load_detector(
    checkpoint: Path | None = None, architecture: str | None = None
) -> torch.nn.Module:
    """Load the configured checkpoint on the CPU for inference."""

    model = read_checkpoint(checkpoint, architecture).build()
    model.eval()

    return model


class Scorer:
    """Reuse the loaded network and mel filters for one evaluation condition."""

    def __init__(self, model: torch.nn.Module, mode: str = "standard") -> None:
        """Keep inference on the device where the model already lives."""

        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.preprocess = AudioPreprocessor(mode)

    def prepare(self, waveform: torch.Tensor) -> torch.Tensor:
        """Reject unusable features before adding a clip to a batch."""

        features = self.preprocess.features(waveform)
        if not torch.isfinite(features).all() or features.std().item() == 0:
            raise InvalidAudioError("Audio has no usable spectral variation")
        return features

    @torch.inference_mode()
    def score_features(self, features: list[torch.Tensor]) -> list[float]:
        """Stack one or more clips and return their unrounded spoof scores."""

        batch = torch.stack(features)

        scores = torch.sigmoid(self.model(batch.to(self.device)))
        if not torch.isfinite(scores).all():
            raise RuntimeError("Detector produced a non-finite score")
        return scores.tolist()

    def score(self, path: str | Path) -> float:
        """Score one path using the same features as training."""

        waveform = self.preprocess.read_mono(path)
        return self.score_features([self.prepare(waveform)])[0]


def predict_spoof_score(
    model: torch.nn.Module, audio_path: str | Path, mode: str = "standard"
) -> float:
    """Return one uncalibrated score, keeping the original public helper."""

    return Scorer(model, mode).score(audio_path)


def predict_audio(model: torch.nn.Module, audio_path: str | Path) -> None:
    """Print the prediction for manual terminal-based checks."""

    prob = predict_spoof_score(model, audio_path)
    if prob >= SPOOF_THRESHOLD:
        print(f"Result: POSITIVE (spoofed) | Confidence: {prob * 100:.2f}%")
    else:
        print(f"Result: NEGATIVE (real) | Confidence: {(1 - prob) * 100:.2f}%")
