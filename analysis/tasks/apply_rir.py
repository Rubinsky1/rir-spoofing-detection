"""Add a measured VOiCES room response to an existing recording."""

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from model.audio.rir import create_spoofed, load_rir
from model.config import SAMPLE_RATE, VOICES_DIR, environment_path

MAX_UPLOAD_BYTES = 100 * 1024 * 1024


def manipulate(input_path: Path, output_path: Path) -> None:
    """Write a mono recording with an additional RIR at 16 kHz."""

    audio, sample_rate = sf.read(input_path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("The recording contains no usable audio.")

    # Estimate the output PCM size before resampling or convolution.
    output_length = (len(audio) * SAMPLE_RATE + sample_rate - 1) // sample_rate
    if 44 + output_length * 2 > MAX_UPLOAD_BYTES:
        raise ValueError("The manipulated recording exceeds 100 MB.")

    if sample_rate != SAMPLE_RATE:
        divisor = math.gcd(sample_rate, SAMPLE_RATE)
        audio = resample_poly(
            audio, SAMPLE_RATE // divisor, sample_rate // divisor
        )

    voices_dir = environment_path("VOICES_DIR", VOICES_DIR)
    # Use one fixed measured RIR for the interactive demo.
    rir = load_rir("rm1", 1, voices_dir=voices_dir)
    if not rir.size or not np.isfinite(rir).all() or not np.any(rir):
        raise ValueError("The VOiCES RIR contains no usable audio.")

    _, manipulated = create_spoofed(audio, rir, len(audio), audio)
    if not np.isfinite(manipulated).all():
        raise ValueError("RIR manipulation produced invalid audio.")

    sf.write(output_path, manipulated, SAMPLE_RATE)
