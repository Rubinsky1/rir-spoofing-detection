import math
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from model.prepare_data import SAMPLE_RATE, create_spoofed, load_rir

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
        audio = resample_poly(audio, SAMPLE_RATE // divisor, sample_rate // divisor)

    rir = load_rir(ROOT_DIR / "VOiCES_devkit", "rm1", 1)
    if not rir.size or not np.isfinite(rir).all() or not np.any(rir):
        raise ValueError("De VOiCES-RIR bevat geen bruikbare audio.")
    _, manipulated = create_spoofed(audio, rir, len(audio), audio)
    if not np.isfinite(manipulated).all():
        raise ValueError("De RIR-manipulatie leverde ongeldige audio op.")
    sf.write(output_path, manipulated, SAMPLE_RATE)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Gebruik: manipulate_rir.py <opname> <uitvoer>")
    try:
        manipulate(sys.argv[1], sys.argv[2])
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"RIR-manipulatie mislukt: {exc}") from exc
