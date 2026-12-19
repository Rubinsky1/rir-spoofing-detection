"""Small networks for auxiliary classifier GAN training on pooled features."""

import torch
from torch import Tensor, nn

from model.architectures.pooled import HIDDEN_SIZE, INPUT_SIZE, PooledMLP

NOISE_SIZE = 32


class AuxiliaryDiscriminator(PooledMLP):
    """Keep the MLP's RIR classifier and add a training-only source decision."""

    def __init__(self) -> None:
        """Use the same hidden features for both decisions."""

        super().__init__()
        self.source_head = nn.Linear(HIDDEN_SIZE, 1)

    def both_logits(self, summaries: Tensor) -> tuple[Tensor, Tensor]:
        """Return dataset-vs-generated and RIR logits, in that order."""

        # A digitally convolved recording still comes from the dataset.
        hidden = self.encoder(summaries)
        source = self.source_head(hidden).squeeze(-1)
        rir = self.class_head(hidden).squeeze(-1)
        return source, rir


class FeatureGenerator(nn.Module):
    """Generate one pooled feature vector for a requested RIR label."""

    def __init__(self) -> None:
        """Reserve one input for the class and the others for random noise."""

        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(NOISE_SIZE + 1, 80),
            nn.LeakyReLU(0.2),
            nn.Linear(80, INPUT_SIZE),
        )

    def forward(self, noise: Tensor, labels: Tensor) -> Tensor:
        """Use the label to choose the class and noise to vary the example."""

        inputs = torch.cat((noise, labels.unsqueeze(1)), dim=1)
        return self.layers(inputs)
