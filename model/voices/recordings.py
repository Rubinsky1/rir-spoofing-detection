"""Read the VOiCES speech and room response recordings at 16 kHz."""

from pathlib import Path

import numpy as np
import soundfile as sf

from model.audio.rir import Waveform
from model.config import SAMPLE_RATE, VOICES_DIR

# Window used to extract the impulse and reverberation tail (seconds).
RIR_START = 1.00
RIR_END = 1.30


def load_audio(path: Path) -> Waveform:
    """Read a non-empty mono recording at the dataset sample rate."""

    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != SAMPLE_RATE:
        raise ValueError("Sample rate must be 16000 Hz")
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    return audio


def load_rir(room: str, mic: int, voices_dir: Path = VOICES_DIR) -> Waveform:
    """Load and energy-normalize the RIR window for a room and microphone."""

    directory = voices_dir / "distant-16k" / "room-response" / room / "impulse"

    matches = sorted(directory.glob(f"*-mc{mic:02d}-*.wav"))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one RIR for {room}, mic {mic}; "
            f"found {len(matches)}"
        )

    rir_recording = load_audio(matches[0])

    # Use the same 300 ms window as the original training data.
    start = int(RIR_START * SAMPLE_RATE)
    end = int(RIR_END * SAMPLE_RATE)
    if len(rir_recording) < end:
        raise ValueError(f"RIR recording too short: {matches[0]}")
    rir = rir_recording[start:end].copy()

    # Centre the samples on zero before scaling their energy to one.
    rir -= np.mean(rir)

    energy = np.sqrt(np.sum(rir**2))
    if not np.isfinite(energy) or energy <= 1e-8:
        raise ValueError(f"RIR window has no usable energy: {matches[0]}")
    rir /= energy + 1e-8

    return rir
