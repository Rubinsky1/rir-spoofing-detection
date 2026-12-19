"""Detectors take log-mel features and return one logit per clip."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn


def build_cnn() -> "nn.Module":
    """Load PyTorch only when a command actually needs the network."""

    from model.architectures.cnn import RIRSpoofDetector

    return RIRSpoofDetector()


def build_temporal_cnn() -> "nn.Module":
    """Create the alternative one-dimensional convolutional detector."""

    from model.architectures.temporal import TemporalCNN

    return TemporalCNN()


def build_mlp() -> "nn.Module":
    """Create the fully connected baseline."""

    from model.architectures.pooled import PooledMLP

    return PooledMLP()


def build_ac_gan() -> "nn.Module":
    """Only the discriminator is needed to score a recording."""

    from model.architectures.adversarial import AuxiliaryDiscriminator

    return AuxiliaryDiscriminator()


# Both command-line tools use these names. Each call creates fresh weights.
DEFAULT_ARCHITECTURE = "cnn"
ARCHITECTURES = {
    "cnn": build_cnn,
    "temporal-cnn": build_temporal_cnn,
    "mlp": build_mlp,
    "ac-gan": build_ac_gan,
}


def build_detector(name: str = DEFAULT_ARCHITECTURE) -> "nn.Module":
    """Construct the requested network before loading or training weights."""

    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {name}")
    return ARCHITECTURES[name]()
