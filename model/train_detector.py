"""CNN, audio preprocessing and training for RIR spoofing detection."""

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from model.config import DATASET_DIR, MODEL_DIR
from model.dataset import (
    RIRSpoofDataset,
    speaker_split_indices,
    validate_test_split,
)
from model.detector import RIRSpoofDetector
from model.preprocessing import AudioPreprocessor, InvalidAudioError

BATCH_SIZE = 16
EPOCHS = 15
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(model, loader):
    """Return separate real and spoofed accuracies for a data loader."""

    model.eval()
    model_device = next(model.parameters()).device
    correct = [0, 0]
    total = [0, 0]

    with torch.no_grad():
        for specs, labels in loader:
            specs, labels = specs.to(model_device), labels.to(model_device)
            preds = (torch.sigmoid(model(specs)) >= 0.5).float()
            for label in (0, 1):
                mask = labels == label
                correct[label] += ((preds == labels) & mask).sum().item()
                total[label] += mask.sum().item()

    if not all(total):
        raise ValueError("Evaluation requires both real and spoofed audio.")

    return tuple(correct[i] / total[i] for i in (0, 1))


def train_epoch(model, loader, criterion, optimizer):
    """Run one training epoch and return the sum of batch losses."""

    model_device = next(model.parameters()).device
    model.train()
    train_loss = 0.0
    for specs, labels in loader:
        specs, labels = specs.to(model_device), labels.to(model_device)
        optimizer.zero_grad()
        outputs = model(specs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    return train_loss


def train_model(
    train_real,
    train_spoof,
    test_real,
    test_spoof,
    epochs=EPOCHS,
    output=MODEL_DIR / "rir_spoof_detector_robust.pth",
    initial_weights=None,
):
    """Train the CNN, select weights on validation and evaluate on test."""

    if epochs < 1:
        raise ValueError("epochs must be at least 1")

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Checkpoint already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    train_set = RIRSpoofDataset(train_real, train_spoof, mode="augment")
    metadata_path = Path(train_real).parent.parent / "train_metadata.csv"
    train_indices, val_indices = speaker_split_indices(train_set, metadata_path)
    validate_test_split(metadata_path, test_real, test_spoof)

    # Select the checkpoint across all three validation conditions.
    modes = ("standard", "short", "leading_silence")
    val_loaders = {
        mode: DataLoader(
            Subset(
                RIRSpoofDataset(train_real, train_spoof, mode=mode), val_indices
            ),
            batch_size=BATCH_SIZE,
            shuffle=False,
        )
        for mode in modes
    }

    print(
        f"Training: {len(train_indices)} wavs; validation: {len(val_indices)} wavs"
        f" per condition (device: {device})"
    )

    train_loader = DataLoader(
        Subset(train_set, train_indices), batch_size=BATCH_SIZE, shuffle=True
    )

    model = RIRSpoofDetector().to(device)
    if initial_weights is not None:
        print(
            "Initial checkpoint provenance may affect the independence of the test results."
        )
        model.load_state_dict(
            torch.load(initial_weights, map_location=device, weights_only=True)
        )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_acc = -1.0

    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer)

        results = {
            mode: evaluate(model, loader)
            for mode, loader in val_loaders.items()
        }
        val_acc = sum(sum(scores) for scores in results.values()) / (
            2 * len(results)
        )
        detail = " | ".join(
            f"{mode}: real {real:.1%}, spoof {spoof:.1%}"
            for mode, (real, spoof) in results.items()
        )
        print(
            f"Epoch {epoch + 1:02d}/{epochs} | Loss: {train_loss / len(train_loader):.4f}"
            f" | Validation: {detail}",
            flush=True,
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), output)

    # Evaluate the best validation checkpoint, not the last epoch.
    model.load_state_dict(
        torch.load(output, map_location=device, weights_only=True)
    )
    print(
        f"Best validation balanced accuracy: {best_acc:.2%}. Saved to {output}"
    )

    for mode in modes:
        test_set = RIRSpoofDataset(test_real, test_spoof, mode=mode)
        test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
        real, spoof = evaluate(model, test_loader)
        print(f"Test {mode}: real {real:.1%}, spoof {spoof:.1%}", flush=True)

    return model


def predict_spoof_score(model, audio_path, mode="standard"):
    """Return the sigmoid spoof score in [0, 1], not a calibrated probability."""

    model.eval()
    model_device = next(model.parameters()).device

    # Inference does not need gradients or optimizer state.
    with torch.inference_mode():
        spec = AudioPreprocessor(mode)(audio_path)
        if not torch.isfinite(spec).all() or spec.std().item() == 0:
            raise InvalidAudioError("Audio has no usable spectral variation")

        logit = model(spec.unsqueeze(0).to(model_device))
        score = torch.sigmoid(logit).item()

    if not math.isfinite(score):
        raise RuntimeError("Detector produced a non-finite score")

    return score


def predict_audio(model, audio_path):
    """Print the prediction for manual terminal-based checks."""

    prob = predict_spoof_score(model, audio_path)
    if prob >= 0.5:
        print(f"Result: POSITIVE (spoofed) | Confidence: {prob * 100:.2f}%")
    else:
        print(f"Result: NEGATIVE (real) | Confidence: {(1 - prob) * 100:.2f}%")


def main():
    """Read training options and launch the training pipeline."""

    parser = argparse.ArgumentParser(
        description="Train the RIR spoofing detector"
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-weights", type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)

    args = parser.parse_args()

    train_model(
        train_real=args.dataset_dir / "train" / "real",
        train_spoof=args.dataset_dir / "train" / "spoofed",
        test_real=args.dataset_dir / "test" / "real",
        test_spoof=args.dataset_dir / "test" / "spoofed",
        epochs=args.epochs,
        output=args.output,
        initial_weights=args.init_weights,
    )


if __name__ == "__main__":
    main()
