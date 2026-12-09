"""CNN, audio preprocessing and training for RIR spoofing detection."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from torch.utils.data import DataLoader, Dataset, Subset

if __package__:  # TODO: Check this requirement
    from .config import DATASET_DIR, MODEL_DIR, SAMPLE_RATE
    from .splits import validation_speakers
else:
    from config import DATASET_DIR, MODEL_DIR, SAMPLE_RATE
    from splits import validation_speakers

DURATION = 4  # seconds
NUM_SAMPLES = SAMPLE_RATE * DURATION

BATCH_SIZE = 16
EPOCHS = 15
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class InvalidAudioError(ValueError):
    """Audio cannot be meaningfully processed by the detector."""


class AudioPreprocessor:
    """Convert audio to normalized log-mel features for the CNN."""

    def __init__(self, mode="standard"):
        """Set up the transforms and choose an input perturbation mode."""

        if mode not in ("standard", "augment", "short", "leading_silence"):
            raise ValueError(f"Unknown preprocessing mode: {mode}")
        self.mode = mode

        # These feature settings must match the trained checkpoint.
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=64
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    def __call__(self, path):
        """Read a recording, apply the selected mode and return its features."""

        try:
            audio, sr = sf.read(path, dtype="float32")
        except (sf.LibsndfileError, ValueError, OSError) as exc:
            raise InvalidAudioError("Cannot read audio file") from exc

        if audio.size == 0 or not np.isfinite(audio).all():
            raise InvalidAudioError(
                "Audio is empty or contains non-finite samples"
            )

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        waveform = torch.from_numpy(audio).unsqueeze(0)

        # Resample here so recorded audio need not use the dataset sample rate.
        if sr != SAMPLE_RATE:
            waveform = torchaudio.transforms.Resample(sr, SAMPLE_RATE)(waveform)

        waveform = self._apply_mode(waveform)

        if waveform.shape[1] < NUM_SAMPLES:
            waveform = torch.nn.functional.pad(
                waveform, (0, NUM_SAMPLES - waveform.shape[1])
            )
        else:
            waveform = waveform[:, :NUM_SAMPLES]

        if self.mode == "standard" and not torch.any(waveform):
            raise InvalidAudioError(
                "The first four seconds contain only silence"
            )
        if self.mode == "augment" and torch.rand(()).item() < 0.5:
            rms = waveform.square().mean().sqrt()
            snr_db = 15 + torch.rand(()).item() * 25
            waveform = waveform + torch.randn_like(waveform) * rms * 10 ** (
                -snr_db / 20
            )

        # Normalize each recording with the same transforms as training.
        spec = self.mel_spectrogram(waveform)
        log_spec = self.amplitude_to_db(spec)
        log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-6)
        return log_spec

    def _apply_mode(self, waveform):
        """Apply training augmentation or a fixed diagnostic perturbation."""

        if self.mode == "augment":
            variant = torch.randint(0, 4, ()).item()
            start = torch.randint(
                0, max(1, waveform.shape[1] - NUM_SAMPLES + 1), ()
            ).item()
            waveform = waveform[:, start : start + NUM_SAMPLES]
            if variant in (1, 3):
                length = torch.randint(
                    int(1.5 * SAMPLE_RATE), int(3.5 * SAMPLE_RATE) + 1, ()
                ).item()
                waveform = waveform[:, :length]
            if variant in (2, 3):
                prefix = torch.randint(
                    int(0.25 * SAMPLE_RATE), SAMPLE_RATE + 1, ()
                ).item()
                waveform = torch.nn.functional.pad(waveform, (prefix, 0))
        elif self.mode == "short":
            waveform = waveform[:, : int(2.3 * SAMPLE_RATE)]
        elif self.mode == "leading_silence":
            waveform = torch.nn.functional.pad(waveform, (SAMPLE_RATE, 0))

        return waveform


def wav_files(directory):
    """List visible WAV paths in the original string-sorted order."""

    return sorted(
        (
            path
            for path in Path(directory).glob("*.wav")
            if not path.name.startswith(".")
        ),
        key=str,
    )


class RIRSpoofDataset(Dataset):
    """Load WAV files from separate real (0) and spoofed (1) directories."""

    def __init__(self, real_dir, spoof_dir, mode="standard"):
        """Collect file paths in stable order without loading audio yet."""

        self.files: list[Path] = []
        self.labels: list[int] = []

        for path in wav_files(real_dir):
            self.files.append(path)
            self.labels.append(0)

        for path in wav_files(spoof_dir):
            self.files.append(path)
            self.labels.append(1)

        self.preprocessor = AudioPreprocessor(mode)

    def __len__(self):
        """Return the number of labeled recordings."""

        return len(self.files)

    def _load_and_preprocess(self, path):
        """Use the same preprocessing as single-file inference."""

        return self.preprocessor(path)

    def __getitem__(self, idx):
        """Return features and the binary target for one recording."""

        log_spec = self._load_and_preprocess(self.files[idx])
        return log_spec, torch.tensor(self.labels[idx], dtype=torch.float32)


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


def speaker_split_indices(dataset, metadata_path, seed=42):
    """Assign dataset indices to train or validation by speaker."""

    with Path(metadata_path).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    speakers_by_file = {}
    for row in rows:
        for column in ("real_file", "spoofed_file"):
            name = row[column]
            if name in speakers_by_file:
                raise ValueError(f"Duplicate filename in metadata: {name}")
            speakers_by_file[name] = row["speaker"]

    file_names = [Path(path).name for path in dataset.files]
    if len(set(file_names)) != len(file_names) or set(file_names) != set(
        speakers_by_file
    ):
        raise ValueError("Training files do not match train_metadata.csv.")

    val_speakers = validation_speakers(speakers_by_file.values(), seed)

    # Noise clips must come from the partition assigned during augmentation.
    for row in rows:
        partition = row.get("noise_partition")
        expected = "validation" if row["speaker"] in val_speakers else "train"
        if partition and partition != expected:
            raise ValueError("Noise partition does not match speaker split")

    train_indices = [
        i
        for i, name in enumerate(file_names)
        if speakers_by_file[name] not in val_speakers
    ]
    val_indices = [
        i
        for i, name in enumerate(file_names)
        if speakers_by_file[name] in val_speakers
    ]

    return train_indices, val_indices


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


def validate_test_split(metadata_path, test_real, test_spoof):
    """Check speaker, noise and filename separation before training."""

    with metadata_path.open(newline="", encoding="utf-8") as file:
        train_speakers = {row["speaker"] for row in csv.DictReader(file)}
    test_metadata = Path(test_real).parent.parent / "test_metadata.csv"
    with test_metadata.open(newline="", encoding="utf-8") as file:
        test_rows = list(csv.DictReader(file))
    if train_speakers & {row["speaker"] for row in test_rows}:
        raise ValueError("Training and test speakers overlap")
    # Check test metadata without choosing another validation split.
    if any(
        row.get("noise_partition") not in (None, "", "test")
        for row in test_rows
    ):
        raise ValueError("Test noise partition must be test")
    test_set = RIRSpoofDataset(test_real, test_spoof)
    test_names = [path.name for path in test_set.files]
    expected_names = [
        row[column]
        for row in test_rows
        for column in ("real_file", "spoofed_file")
    ]
    if len(set(test_names)) != len(test_names) or sorted(test_names) != sorted(
        expected_names
    ):
        raise ValueError("Test files do not match test_metadata.csv")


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
