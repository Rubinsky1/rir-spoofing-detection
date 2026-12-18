"""Read and apply measured room impulse responses."""

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from model.config import SAMPLE_RATE, VOICES_DIR

# Window used to extract the impulse and reverberation tail (seconds).
RIR_START = 1.00
RIR_END = 1.30


def load_audio(path):
    """Read a non-empty mono recording at the dataset sample rate."""

    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != SAMPLE_RATE:
        raise ValueError("Sample rate must be 16000 Hz")
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    return audio


def load_rir(room, mic, voices_dir=VOICES_DIR):
    """Load and energy-normalize the RIR window for a room and microphone."""

    directory = voices_dir / "distant-16k" / "room-response" / room / "impulse"

    matches = sorted(directory.glob(f"*-mc{mic:02d}-*.wav"))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one RIR for {room}, mic {mic}; "
            f"found {len(matches)}"
        )

    rir_recording = load_audio(matches[0])

    # Keep the existing measurement window, rather than the entire recording.
    start = int(RIR_START * SAMPLE_RATE)
    end = int(RIR_END * SAMPLE_RATE)
    if len(rir_recording) < end:
        raise ValueError(f"RIR recording too short: {matches[0]}")
    rir = rir_recording[start:end].copy()

    # Remove the DC offset before normalizing the impulse response.
    rir -= np.mean(rir)

    energy = np.sqrt(np.sum(rir**2))
    if not np.isfinite(energy) or energy <= 1e-8:
        raise ValueError(f"RIR window has no usable energy: {matches[0]}")
    rir /= energy + 1e-8

    return rir


def match_length(audio, target_length):
    """Trim or zero-pad audio to the requested sample count."""

    if len(audio) > target_length:
        return audio[:target_length]
    if len(audio) < target_length:
        return np.pad(audio, (0, target_length - len(audio)))

    return audio


def create_spoofed(source, rir, target_length, real_audio):
    """Convolve source speech with an RIR and match the reference level."""

    spoofed = fftconvolve(source, rir, mode="full")

    spoofed = match_length(spoofed, target_length)

    # Match RMS to reduce loudness as a shortcut for classification.
    real_rms = np.sqrt(np.mean(real_audio**2))
    spoofed_rms = np.sqrt(np.mean(spoofed**2))

    if (
        not np.isfinite([real_rms, spoofed_rms]).all()
        or min(real_rms, spoofed_rms) <= 1e-8
    ):
        raise ValueError("Cannot match RMS of silent or invalid audio")
    spoofed *= real_rms / spoofed_rms

    peak = max(np.max(np.abs(real_audio)), np.max(np.abs(spoofed)))

    # Scale both signals together to avoid clipping.
    if peak > 0.99:
        scale = 0.99 / peak
        real_audio = real_audio * scale
        spoofed = spoofed * scale

    return real_audio, spoofed
