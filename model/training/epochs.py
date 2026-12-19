"""Train or evaluate the detector one batch at a time."""

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from model.config import SPOOF_THRESHOLD
from model.data.dataset import Example
from model.training.adversarial import AdversarialTrainer

Loader = DataLoader[Example]


def evaluate(model: nn.Module, loader: Loader) -> tuple[float, float]:
    """Return separate real and spoofed accuracies for a data loader."""

    model.eval()
    model_device = next(model.parameters()).device
    correct = [0, 0]
    total = [0, 0]

    # Count the two classes separately so one cannot hide errors in the other.
    with torch.no_grad():
        for specs, labels in loader:
            specs, labels = specs.to(model_device), labels.to(model_device)
            preds = (torch.sigmoid(model(specs)) >= SPOOF_THRESHOLD).float()
            for label in (0, 1):
                mask = labels == label
                correct[label] += int(((preds == labels) & mask).sum().item())
                total[label] += int(mask.sum().item())

    if not all(total):
        raise ValueError("Evaluation requires both real and spoofed audio.")

    return correct[0] / total[0], correct[1] / total[1]


def train_epoch(
    model: nn.Module,
    loader: Loader,
    criterion: nn.Module,
    optimizer: Optimizer,
    adversary: AdversarialTrainer | None = None,
) -> float:
    """Run one training epoch and return the sum of batch losses."""

    model_device = next(model.parameters()).device
    model.train()
    train_loss = 0.0
    for specs, labels in loader:
        specs, labels = specs.to(model_device), labels.to(model_device)

        if adversary is not None:
            train_loss += adversary.train_batch(specs, labels, optimizer)
            continue

        # Start each update with fresh gradients for this batch.
        optimizer.zero_grad()
        outputs = model(specs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    return train_loss
