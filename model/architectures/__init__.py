"""Each detector maps log-mel features to one logit per clip."""

from torch import nn

from model.architectures.adversarial import AuxiliaryDiscriminator
from model.architectures.cnn import RIRSpoofDetector
from model.architectures.pooled import PooledMLP
from model.architectures.temporal import TemporalCNN

# Only the discriminator is needed for inference with adversarial weights.
ARCHITECTURES: dict[str, type[nn.Module]] = {
    "cnn": RIRSpoofDetector,
    "temporal-cnn": TemporalCNN,
    "mlp": PooledMLP,
    "ac-gan": AuxiliaryDiscriminator,
}


def build_detector(name: str) -> nn.Module:
    """Construct fresh weights for training or checkpoint loading."""

    if name not in ARCHITECTURES:
        raise ValueError(
            f"Choose an architecture from {', '.join(ARCHITECTURES)}"
        )
    return ARCHITECTURES[name]()
