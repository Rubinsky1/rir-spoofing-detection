"""Use separate noise segments for training, validation and testing."""

from pathlib import Path

import numpy as np
import soundfile as sf

from model.audio.rir import Waveform
from model.config import SAMPLE_RATE
from model.storage import name

# Fractions of each long noise recording reserved for the three groups.
PARTITIONS = {"train": (0.0, 0.6), "validation": (0.6, 0.8), "test": (0.8, 1.0)}


def noise_bounds(frames: int, partition: str) -> tuple[int, int]:
    """Convert a noise partition to sample offsets."""

    start, end = PARTITIONS[partition]
    return int(frames * start), int(frames * end)


def read_noise(
    path: Path, length: int, partition: str, rng: np.random.Generator
) -> tuple[Waveform, int]:
    """Choose a non-silent segment inside the assigned noise partition."""

    with sf.SoundFile(path) as file:
        if file.samplerate != SAMPLE_RATE or file.channels != 1:
            raise ValueError(f"Expected mono {SAMPLE_RATE} Hz noise: {path}")
        start, end = noise_bounds(len(file), partition)
        if end - start < length:
            raise ValueError(
                f"Noise partition {partition} is too short: {path}"
            )

        # Retry when a randomly selected segment is silent.
        for _ in range(10):
            offset = int(rng.integers(start, end - length + 1))
            file.seek(offset)
            audio = file.read(length, dtype="float32")
            if np.isfinite(audio).all() and np.sqrt(np.mean(audio**2)) > 1e-8:
                return audio, offset
    raise ValueError(f"Could not find non-silent noise in {path} ({partition})")


def mix_pair(
    real: Waveform, spoofed: Waveform, noise: Waveform, snr_db: float
) -> tuple[Waveform, Waveform]:
    """Mix the same noise into both recordings at a reference SNR."""

    real_rms = np.sqrt(np.mean(real**2))
    noise_rms = np.sqrt(np.mean(noise**2))
    if (
        not np.isfinite([real_rms, noise_rms]).all()
        or min(real_rms, noise_rms) <= 1e-8
    ):
        raise ValueError("Cannot mix silent speech or noise.")

    # A larger signal-to-noise ratio (dB) makes the background quieter.
    scaled_noise = noise * (real_rms / noise_rms) * 10 ** (-snr_db / 20)
    mixed_real, mixed_spoof = real + scaled_noise, spoofed + scaled_noise

    # Apply one clipping-prevention gain to the whole pair.
    peak = max(np.max(np.abs(mixed_real)), np.max(np.abs(mixed_spoof)))
    if peak > 0.99:
        scale = 0.99 / peak
        mixed_real *= scale
        mixed_spoof *= scale

    return mixed_real, mixed_spoof


def find_noise(noise_dir: Path, room: str, mic: str, kind: str) -> Path:
    """Find the distractor recording for this room and microphone."""

    pattern = f"*-mc{int(mic):02d}-*.wav"
    matches = list((noise_dir / name(room) / kind).glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {kind} noise file for {room} mic {mic}; "
            f"found {len(matches)}"
        )

    return matches[0]
