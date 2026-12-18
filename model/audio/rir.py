"""Apply a room impulse response to a speech waveform."""

import numpy as np
from numpy.typing import NDArray
from scipy.signal import fftconvolve

Waveform = NDArray[np.float32]


def match_length(audio: Waveform, target_length: int) -> Waveform:
    """Trim or zero-pad audio to the requested sample count."""

    if len(audio) > target_length:
        return audio[:target_length]
    if len(audio) < target_length:
        return np.pad(audio, (0, target_length - len(audio)))

    return audio


def create_spoofed(
    source: Waveform, rir: Waveform, target_length: int, real_audio: Waveform
) -> tuple[Waveform, Waveform]:
    """Convolve source speech with an RIR and match the reference level."""

    # Each input sample contributes its own delayed copy of the room response.
    spoofed = fftconvolve(source, rir, mode="full")

    spoofed = match_length(spoofed, target_length)

    # Match average signal levels (RMS) so volume alone gives no easy clue.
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
