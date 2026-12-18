"""Detectors take log-mel features and return one logit per clip."""

from __future__ import annotations  # FIXME: Check this, as it is deprecated

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn


def build_cnn() -> nn.Module:
    """Load PyTorch only when a command actually needs the network."""

    from model.architectures.cnn import RIRSpoofDetector

    return RIRSpoofDetector()


# Both command-line tools use these names. Each call creates fresh weights.
DEFAULT_ARCHITECTURE = "cnn"
ARCHITECTURES = {"cnn": build_cnn}


def build_detector(name: str = DEFAULT_ARCHITECTURE) -> nn.Module:
    """Construct the requested network before loading or training weights."""

    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {name}")
    return ARCHITECTURES[name]()
