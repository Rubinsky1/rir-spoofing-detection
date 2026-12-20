"""Small fully connected classifiers for the same log-mel inputs as the CNN."""

from torch import Tensor, nn

from model.audio.preprocessing import N_MELS

TIME_BINS = 4
INPUT_SIZE = N_MELS * TIME_BINS
HIDDEN_SIZE = 48


class PooledMLP(nn.Module):
    """Use a short summary of each mel band instead of sliding filters."""

    def __init__(self) -> None:
        """Learn a shared representation and a binary RIR decision."""

        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((N_MELS, TIME_BINS))
        self.encoder = nn.Sequential(
            nn.Linear(INPUT_SIZE, 80),
            nn.LeakyReLU(0.2),
            nn.Linear(80, HIDDEN_SIZE),
            nn.LeakyReLU(0.2),
        )
        self.class_head = nn.Linear(HIDDEN_SIZE, 1)

    def summarize(self, features: Tensor) -> Tensor:
        """Average four intervals per band, keeping the batch dimension."""

        return self.pool(features).flatten(1)

    def forward(self, features: Tensor) -> Tensor:
        """Return one RIR class logit per clip."""

        hidden = self.encoder(self.summarize(features))
        return self.class_head(hidden).squeeze(-1)
