"""Audio features and perturbations shared by training and inference."""

import numpy as np
import soundfile as sf
import torch
import torchaudio

from model.config import SAMPLE_RATE

DURATION = 4  # seconds
NUM_SAMPLES = SAMPLE_RATE * DURATION


class InvalidAudioError(ValueError):
    """Audio cannot be meaningfully processed by the detector."""


class AudioPreprocessor:
    """Convert audio to normalized log-mel features for the CNN."""

    def __init__(self, mode="standard"):
        """Set up the transforms and choose an input perturbation mode."""

        if mode not in ("standard", "augment", "short", "leading_silence"):
            raise ValueError(f"Unknown preprocessing mode: {mode}")
        self.mode = mode

        # These feature settings must match the trained checkpoint.
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=64
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    def __call__(self, path):
        """Read a recording, apply the selected mode and return its features."""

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

        waveform = self._apply_mode(waveform)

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

        # Normalize each recording with the same transforms as training.
        spec = self.mel_spectrogram(waveform)
        log_spec = self.amplitude_to_db(spec)
        log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-6)
        return log_spec

    def _apply_mode(self, waveform):
        """Apply training augmentation or a fixed diagnostic perturbation."""

        if self.mode == "augment":
            variant = torch.randint(0, 4, ()).item()
            start = torch.randint(
                0, max(1, waveform.shape[1] - NUM_SAMPLES + 1), ()
            ).item()
            waveform = waveform[:, start : start + NUM_SAMPLES]
            if variant in (1, 3):
                length = torch.randint(
                    int(1.5 * SAMPLE_RATE), int(3.5 * SAMPLE_RATE) + 1, ()
                ).item()
                waveform = waveform[:, :length]
            if variant in (2, 3):
                prefix = torch.randint(
                    int(0.25 * SAMPLE_RATE), SAMPLE_RATE + 1, ()
                ).item()
                waveform = torch.nn.functional.pad(waveform, (prefix, 0))
        elif self.mode == "short":
            waveform = waveform[:, : int(2.3 * SAMPLE_RATE)]
        elif self.mode == "leading_silence":
            waveform = torch.nn.functional.pad(waveform, (SAMPLE_RATE, 0))

        return waveform
