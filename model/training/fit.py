"""Fit the detector and keep the epoch with the best validation result."""

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from model import storage
from model.architectures import build_detector
from model.architectures.adversarial import AuxiliaryDiscriminator
from model.checkpoints import Checkpoint, TrainingInfo, read_checkpoint
from model.config import EVALUATION_MODES
from model.data.dataset import Example, RIRSpoofDataset
from model.data.layout import DatasetSplit
from model.data.splits import load_splits
from model.progress import track
from model.training.adversarial import AdversarialTrainer
from model.training.epochs import evaluate, train_epoch

Loader = DataLoader[Example]

BATCH_SIZE = 16


def make_loaders(root: Path, seed: int) -> tuple[Loader, dict[str, Loader]]:
    """The same speakers stay in validation under all three conditions."""

    splits = load_splits(root)
    if "train" not in splits:
        raise ValueError("This dataset only contains test pairs")

    source = DatasetSplit(root, "train")
    train = RIRSpoofDataset(source, splits["train"], "augment")
    validation = splits["validation"]
    print(
        f"Training on {len(train)} clips, validating on {2 * len(validation)}"
    )

    # A separate generator keeps the example order independent of the model.
    loader = DataLoader(
        train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loaders = {
        mode: DataLoader(
            RIRSpoofDataset(source, validation, mode), batch_size=BATCH_SIZE
        )
        for mode in EVALUATION_MODES
    }
    return loader, val_loaders


def train_model(
    dataset: str,
    name: str,
    architecture: str | None,
    epochs: int,
    seed: int,
    initial: str | None,
) -> None:
    """Select weights on validation speakers. Test audio stays in evaluate."""

    output = storage.new_output(storage.checkpoint(name))
    train_loader, val_loaders = make_loaders(storage.dataset(dataset), seed)
    device = torch.accelerator.current_accelerator(
        check_available=True
    ) or torch.device("cpu")
    torch.manual_seed(seed)
    if initial is None:
        architecture = architecture or "cnn"
        model = build_detector(architecture)
    else:
        checkpoint = read_checkpoint(initial)
        if architecture and architecture != checkpoint.architecture:
            raise ValueError(f"{initial} uses {checkpoint.architecture}")
        architecture = checkpoint.architecture
        model = checkpoint.build()
        print(
            "Check whether the starting checkpoint has seen your test speakers."
        )

    print(f"{architecture} on {device}, seed {seed}")
    model.to(device)
    optimizer = Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    adversary = None
    if isinstance(model, AuxiliaryDiscriminator):
        adversary = AdversarialTrainer(model, seed)

    # Keep the first random crop independent of how many weights we initialized.
    torch.manual_seed(seed)
    best = None
    best_acc = -1.0
    for epoch in range(1, epochs + 1):
        batches = track(train_loader, f"Train {epoch}/{epochs}")
        loss = train_epoch(model, batches, criterion, optimizer, adversary)
        results = {
            mode: evaluate(model, track(loader, f"Validate {mode}"))
            for mode, loader in val_loaders.items()
        }
        # Give each class and each recording condition equal weight.
        accuracy = sum(sum(pair) for pair in results.values()) / (
            2 * len(results)
        )
        detail = " | ".join(
            f"{mode}: real {real:.1%}, spoof {spoof:.1%}"
            for mode, (real, spoof) in results.items()
        )
        print(
            f"Epoch {epoch}/{epochs}"
            f" | Loss {loss / len(train_loader):.4f}"
            f" | {detail}",
            flush=True,
        )

        if accuracy > best_acc:
            best_acc = accuracy
            training = TrainingInfo(
                epoch, accuracy, seed, initial is not None, dataset
            )
            # state_dict alone shares the tensors that later epochs update.
            best = Checkpoint(
                architecture, deepcopy(model.state_dict()), training
            )

    if best is None:
        raise ValueError("At least one training epoch is required")
    best.save(output)
    print(f"Best validation balanced accuracy: {best_acc:.2%}. Saved {output}")
