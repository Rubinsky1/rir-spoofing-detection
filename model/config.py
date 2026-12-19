"""Shared audio settings and default paths for the Python tools."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "model"
VOICES_DIR = ROOT_DIR / "VOiCES_devkit"
DATASET_DIR = MODEL_DIR / "dataset_voices"
DEFAULT_CHECKPOINT = ROOT_DIR / "rir_spoof_detector.pth"

SAMPLE_RATE = 16_000
EPOCHS = 15
TRAINING_SEED = 42
SPOOF_THRESHOLD = 0.5
EVALUATION_MODES = ("standard", "short", "leading_silence")


def environment_path(name: str, default: Path) -> Path:
    """Resolve an optional environment override relative to the repository."""

    path = Path(os.environ.get(name, str(default)))
    return ROOT_DIR / path if not path.is_absolute() else path
