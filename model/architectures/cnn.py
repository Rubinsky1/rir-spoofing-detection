"""Convolution classifier for room-acoustic manipulation."""

import torch.nn as nn
from torch import Tensor


class RIRSpoofDetector(nn.Module):
    """Map log-mel spectrograms to a single spoofing logit."""

    def __init__(self) -> None:
        """Build the feature extractor and binary classifier."""

        super().__init__()

        # Input shape is (batch, channel, frequency band, time step).
        self.convolution_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            # Summarise each of the 64 feature maps with one average.
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return one logit per input in the batch."""

        features = self.convolution_layers(x)
        # Keep the batch dimension even when scoring a single clip.
        return self.classifier(features).squeeze(-1)
