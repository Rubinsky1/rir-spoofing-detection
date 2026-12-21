"""Load a trained detector and score individual recordings."""

from io import BytesIO
from pathlib import Path

import torch

from model.audio.preprocessing import AudioPreprocessor
from model.config import SPOOF_THRESHOLD
from model.errors import InvalidAudioError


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

    def score(self, path: Path | BytesIO) -> float:
        """Score one path using the same features as training."""

        waveform = self.preprocess.read_mono(path)
        return self.score_features([self.prepare(waveform)])[0]

    def predict(
        self, audio: Path | BytesIO, filename: str, size: int
    ) -> dict[str, object]:
        """Only the app and file predictions use percentages."""

        score = self.score(audio)
        return {
            "filename": filename,
            "sizeBytes": size,
            "manipulated": score >= SPOOF_THRESHOLD,
            "score": score * 100,
        }
