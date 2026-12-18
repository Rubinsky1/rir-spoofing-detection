"""Convolution classifier for room-acoustic manipulation."""

import torch.nn as nn


class RIRSpoofDetector(nn.Module):
    """Map log-mel spectrograms to a single spoofing logit."""

    def __init__(self):
        """Build the feature extractor and binary classifier."""

        super().__init__()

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
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        """Return one logit per input in the batch."""

        features = self.convolution_layers(x)
        return self.classifier(features).squeeze(-1)
