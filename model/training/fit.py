"""Train the RIR spoofing detector and evaluate the best checkpoint."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from model.architectures import DEFAULT_ARCHITECTURE, build_detector
from model.architectures.adversarial import AuxiliaryDiscriminator
from model.architectures.pooled import PooledMLP
from model.checkpoints import (
    TrainingInfo,
    load_weights,
    read_checkpoint,
    save_checkpoint,
)
from model.config import EPOCHS, EVALUATION_MODES, MODEL_DIR, TRAINING_SEED
from model.data.dataset import (
    RIRSpoofDataset,
    speaker_split_indices,
    validate_test_split,
)
from model.data.layout import DatasetSplit
from model.training.adversarial import AdversarialTrainer
from model.training.epochs import Loader, evaluate, train_epoch

BATCH_SIZE = 16
device = torch.accelerator.current_accelerator(
    check_available=True
) or torch.device("cpu")


def make_loaders(
    train: DatasetSplit, test: DatasetSplit, seed: int = TRAINING_SEED
) -> tuple[Loader, dict[str, Loader]]:
    """Reuse the same held-out speakers for all validation conditions."""

    rows = train.read_pairs("speaker")
    train_set = RIRSpoofDataset(train, mode="augment")
    train_indices, val_indices = speaker_split_indices(train_set, rows)
    validate_test_split(rows, test)

    val_loaders = {
        mode: DataLoader(
            Subset(RIRSpoofDataset(train, mode=mode), val_indices),
            batch_size=BATCH_SIZE,
            shuffle=False,
        )
        for mode in EVALUATION_MODES
    }

    print(
        f"Training: {len(train_indices)} wavs; "
        f"validation: {len(val_indices)} wavs"
        f" per condition (device: {device})"
    )

    # Larger networks draw more random numbers during initialization.
    # A separate generator keeps the example order independent of that draw.
    train_loader = DataLoader(
        Subset(train_set, train_indices),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    return train_loader, val_loaders


def train_model(
    dataset_dir: Path,
    epochs: int = EPOCHS,
    output: Path = MODEL_DIR / "rir_spoof_detector_robust.pth",
    initial_weights: Path | None = None,
    architecture: str | None = None,
    seed: int = TRAINING_SEED,
    validation_only: bool = False,
) -> nn.Module:
    """
    Train a detector, optionally leaving test audio for a later comparison.
    """

    if epochs < 1:
        raise ValueError("epochs must be at least 1")

    if not 0 <= seed < 2**63:
        raise ValueError("Use a non-negative seed smaller than 2**63")

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Checkpoint already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    if initial_weights is None:
        architecture = architecture or DEFAULT_ARCHITECTURE
        model = build_detector(architecture)
    else:
        print(
            "Initial checkpoint provenance may affect the independence "
            "of the test results."
        )
        checkpoint = read_checkpoint(initial_weights, architecture)
        architecture = checkpoint.architecture
        model = checkpoint.build()
    model.to(device)

    train = DatasetSplit(dataset_dir, "train")
    test = DatasetSplit(dataset_dir, "test")
    train_loader, val_loaders = make_loaders(train, test, seed)
    print(f"Architecture: {architecture} | Training seed: {seed}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    adversary = None
    if isinstance(model, AuxiliaryDiscriminator):
        adversary = AdversarialTrainer(model, seed)
    if isinstance(model, PooledMLP):
        # Both MLP runs should see the same crops after model initialization.
        torch.manual_seed(seed)

    best_acc = -1.0

    for epoch in range(epochs):
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, adversary
        )

        results = {
            mode: evaluate(model, loader)
            for mode, loader in val_loaders.items()
        }
        # Each mode contributes two accuracies, one for each class.
        val_acc = sum(sum(scores) for scores in results.values()) / (
            2 * len(results)
        )
        detail = " | ".join(
            f"{mode}: real {real:.1%}, spoof {spoof:.1%}"
            for mode, (real, spoof) in results.items()
        )
        print(
            f"Epoch {epoch + 1:02d}/{epochs}"
            f" | Loss: {train_loss / len(train_loader):.4f}"
            f" | Validation: {detail}",
            flush=True,
        )

        if val_acc > best_acc:
            best_acc = val_acc
            training = TrainingInfo(
                best_epoch=epoch + 1,
                validation_balanced_accuracy=val_acc,
                seed=seed,
                initialized_from_checkpoint=initial_weights is not None,
            )
            save_checkpoint(output, model, architecture, training)

    # The best validation score may have come from an earlier epoch.
    load_weights(model, output)
    print(
        f"Best validation balanced accuracy: {best_acc:.2%}. Saved to {output}"
    )

    if validation_only:
        print("Skipped test scoring.")
        return model

    for mode in EVALUATION_MODES:
        test_set = RIRSpoofDataset(test, mode=mode)
        test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
        real, spoof = evaluate(model, test_loader)
        print(f"Test {mode}: real {real:.1%}, spoof {spoof:.1%}", flush=True)

    return model
