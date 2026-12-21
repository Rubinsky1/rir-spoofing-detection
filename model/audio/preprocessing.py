"""Audio features and perturbations shared by training and inference."""

from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio  # type: ignore[import-untyped]

from model.config import EVALUATION_MODES, SAMPLE_RATE
from model.errors import InvalidAudioError

DURATION = 4  # seconds
NUM_SAMPLES = SAMPLE_RATE * DURATION
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 64
NORMALIZATION_EPS = 1e-6


def feature_settings() -> dict[str, int | float | str]:
    """Describe the exact input expected by a trained detector."""

    return {
        "transform": "mono-log-mel-per-clip-v1",
        "sample_rate": SAMPLE_RATE,
        "duration_seconds": DURATION,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "normalization_eps": NORMALIZATION_EPS,
    }


class AudioPreprocessor:
    """Convert audio to normalized log-mel features for the CNN."""

    def __init__(self, mode: str = "standard") -> None:
        """Set up the transforms and choose an input perturbation mode."""

        if mode not in (*EVALUATION_MODES, "augment"):
            raise ValueError(f"Unknown preprocessing mode: {mode}")
        self.mode = mode

        # These feature settings must match the trained checkpoint.
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    def __call__(self, path: str | Path) -> torch.Tensor:
        """Read a recording, apply the selected mode and return its features."""

        return self.features(self.read_mono(path))

    def features(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Transform one already decoded mono waveform at the model sample rate.
        """

        waveform = self._apply_mode(waveform)

        # Keep the first four seconds and fill any missing samples with silence.
        if waveform.shape[1] < NUM_SAMPLES:
            waveform = torch.nn.functional.pad(
                waveform, (0, NUM_SAMPLES - waveform.shape[1])
            )
        else:
            waveform = waveform[:, :NUM_SAMPLES]

        if self.mode == "standard" and not torch.any(waveform):
            raise InvalidAudioError(
                "The first four seconds contain only silence"
            )

        if self.mode == "augment" and torch.rand(()).item() < 0.5:
            rms = waveform.square().mean().sqrt()
            snr_db = 15 + torch.rand(()).item() * 25
            waveform = waveform + torch.randn_like(waveform) * rms * 10 ** (
                -snr_db / 20
            )

        # A column shows the energy in 64 frequency bands at a single time.
        spec = self.mel_spectrogram(waveform)
        log_spec = self.amplitude_to_db(spec)
        log_spec = (log_spec - log_spec.mean()) / (
            log_spec.std() + NORMALIZATION_EPS
        )
        return log_spec

    @staticmethod
    def read_mono(path: str | Path | BytesIO) -> torch.Tensor:
        """Return one audio channel at the sample rate used in training."""

        try:
            audio, sr = sf.read(path, dtype="float32")
        except (sf.LibsndfileError, ValueError, OSError) as exc:
            raise InvalidAudioError("Cannot read audio file") from exc

        if audio.size == 0 or not np.isfinite(audio).all():
            raise InvalidAudioError(
                "Audio is empty or contains non-finite samples"
            )

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        waveform = torch.from_numpy(audio).unsqueeze(0)

        # Resample here so recorded audio need not use the dataset sample rate.
        if sr != SAMPLE_RATE:
            waveform = torchaudio.transforms.Resample(sr, SAMPLE_RATE)(waveform)

        return waveform

    def _apply_mode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Use fixed changes when comparing models on the same recordings."""

        if self.mode == "augment":
            return self._random_crop(waveform)
        if self.mode == "short":
            return waveform[:, : int(2.3 * SAMPLE_RATE)]
        if self.mode == "leading_silence":
            return torch.nn.functional.pad(waveform, (SAMPLE_RATE, 0))

        return waveform

    @staticmethod
    def _random_crop(waveform: torch.Tensor) -> torch.Tensor:
        """Train on different stretches of speech, sometimes after a pause."""

        # Four equally likely cases: crop, shorten, add silence, or do both.
        variant = int(torch.randint(0, 4, ()).item())
        last_start = max(0, waveform.shape[1] - NUM_SAMPLES)
        start = int(torch.randint(0, last_start + 1, ()).item())
        waveform = waveform[:, start : start + NUM_SAMPLES]

        if variant in (1, 3):
            length = torch.randint(
                int(1.5 * SAMPLE_RATE), int(3.5 * SAMPLE_RATE) + 1, ()
            )
            waveform = waveform[:, : int(length.item())]

        if variant in (2, 3):
            prefix = torch.randint(int(0.25 * SAMPLE_RATE), SAMPLE_RATE + 1, ())
            waveform = torch.nn.functional.pad(
                waveform, (int(prefix.item()), 0)
            )

        return waveform
