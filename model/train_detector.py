"""Keep the imports used by older experiments and forward the training CLI."""

import sys

from model.architectures.cnn import RIRSpoofDetector
from model.audio.preprocessing import AudioPreprocessor
from model.cli import main
from model.errors import InvalidAudioError
from model.inference import predict_audio, predict_spoof_score
from model.training.fit import device, train_model

__all__ = [
    "AudioPreprocessor",
    "InvalidAudioError",
    "RIRSpoofDetector",
    "device",
    "predict_audio",
    "predict_spoof_score",
    "train_model",
]

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
