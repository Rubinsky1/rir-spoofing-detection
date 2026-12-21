"""One auxiliary classifier GAN update for each training batch."""

import torch
from torch import Tensor, nn
from torch.optim import Adam, Optimizer

from model.architectures.adversarial import (
    NOISE_SIZE,
    AuxiliaryDiscriminator,
    FeatureGenerator,
)


class AdversarialTrainer:
    """Keep the generator and its optimizer alive across training epochs."""

    def __init__(self, detector: AuxiliaryDiscriminator, seed: int) -> None:
        """
        Draw noise separately so it does not change the audio augmentation.
        """

        self.detector = detector
        self.generator = FeatureGenerator().to(
            next(detector.parameters()).device
        )
        self.optimizer = Adam(self.generator.parameters(), lr=1e-3)
        self.random = torch.Generator().manual_seed(seed)
        self.loss = nn.BCEWithLogitsLoss()

    def train_batch(
        self, features: Tensor, labels: Tensor, detector_optimizer: Optimizer
    ) -> float:
        """
        Train both networks and report the class loss on recorded examples.
        """

        # Request the same mix of classes as the current training batch.
        noise = torch.randn(len(labels), NOISE_SIZE, generator=self.random)
        generated = self.generator(noise.to(labels.device), labels)

        detector_optimizer.zero_grad()
        observed = self.detector.summarize(features)
        source, classes = self.detector.both_logits(observed)
        # Detach cuts the connection to the generator for this first update.
        fake_source, fake_classes = self.detector.both_logits(
            generated.detach()
        )
        class_loss = self.loss(classes, labels)
        source_loss = self.loss(source, torch.ones_like(source))
        fake_loss = self.loss(fake_source, torch.zeros_like(fake_source))
        detector_loss = (
            class_loss
            + self.loss(fake_classes, labels)
            + source_loss
            + fake_loss
        ) / 2
        detector_loss.backward()
        detector_optimizer.step()

        self.train_generator(generated, labels)
        return class_loss.item()

    def train_generator(self, generated: Tensor, labels: Tensor) -> None:
        """Ask the updated detector to rate the generated features again."""

        self.optimizer.zero_grad()
        source, classes = self.detector.both_logits(generated)
        # Fool the source head while keeping the requested RIR class.
        loss = self.loss(source, torch.ones_like(source)) + self.loss(
            classes, labels
        )
        loss.backward(inputs=tuple(self.generator.parameters()))
        self.optimizer.step()
