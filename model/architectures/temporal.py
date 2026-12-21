"""Convolve along time while keeping the mel bands in a fixed order."""

from torch import Tensor, nn

from model.audio.preprocessing import N_MELS


class TemporalCNN(nn.Module):
    """Treat the energy in each frequency band as a separate input channel."""

    def __init__(self) -> None:
        """Learn short temporal patterns and average them over the clip."""

        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(N_MELS, 48, kernel_size=5, padding=2),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(48, 48, kernel_size=3, padding=1),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(48, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, features: Tensor) -> Tensor:
        """Return one logit per clip, including batches of size one."""

        # Remove only the mono channel. Conv1d expects (batch, bands, time).
        patterns = self.layers(features.squeeze(1))
        return self.classifier(patterns).squeeze(-1)
