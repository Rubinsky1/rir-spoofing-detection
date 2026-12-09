import math
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from model.prepare_data import SAMPLE_RATE, VOICES_DIR, create_spoofed, load_rir

MAX_UPLOAD_BYTES = 100 * 1024 * 1024


def manipulate(input_path, output_path):
    audio, sample_rate = sf.read(input_path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("De opname bevat geen bruikbare audio.")
    output_length = (len(audio) * SAMPLE_RATE + sample_rate - 1) // sample_rate
    if 44 + output_length * 2 > MAX_UPLOAD_BYTES:
        raise ValueError("De gemanipuleerde opname is groter dan 100 MB.")
    if sample_rate != SAMPLE_RATE:
        divisor = math.gcd(sample_rate, SAMPLE_RATE)
        audio = resample_poly(
            audio, SAMPLE_RATE // divisor, sample_rate // divisor
        )

    voices_dir = Path(os.environ.get("VOICES_DIR", str(VOICES_DIR)))
    rir = load_rir("rm1", 1, voices_dir=voices_dir)
    if not rir.size or not np.isfinite(rir).all() or not np.any(rir):
        raise ValueError("De VOiCES-RIR bevat geen bruikbare audio.")
    _, manipulated = create_spoofed(audio, rir, len(audio), audio)
    if not np.isfinite(manipulated).all():
        raise ValueError("De RIR-manipulatie leverde ongeldige audio op.")
    sf.write(output_path, manipulated, SAMPLE_RATE)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(
            "Gebruik: python -m analysis.manipulate_rir <opname> <uitvoer>"
        )
    try:
        manipulate(sys.argv[1], sys.argv[2])
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"RIR-manipulatie mislukt: {exc}") from exc
