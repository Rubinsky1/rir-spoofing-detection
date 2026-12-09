import argparse
import csv
import glob
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from torch.utils.data import DataLoader, Dataset, Subset

if __package__:
    from .splits import validation_speakers
else:
    from splits import validation_speakers

# sound data sample configs
SAMPLE_RATE = 16000
DURATION = 4  # seconds
NUM_SAMPLES = SAMPLE_RATE * DURATION
ROOT_DIR = Path(__file__).resolve().parents[1]

# Model configs
BATCH_SIZE = 16
EPOCHS = 15
# This model has been tested on an RTX 4070 laptop GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class InvalidAudioError(ValueError):
    """Audio cannot be meaningfully processed by the detector."""


class AudioPreprocessor:
    def __init__(self, mode="standard"):
        if mode not in ("standard", "augment", "short", "leading_silence"):
            raise ValueError(f"Unknown preprocessing mode: {mode}")
        self.mode = mode
        # set up mel spectogram
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=64
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    # preprocessing data: obtain the log-mel spectogram
    def __call__(self, path):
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

        # if sample rate is not 16000 HZ resample (can be excluded if all data is already 16000 HZ)
        if sr != SAMPLE_RATE:
            waveform = torchaudio.transforms.Resample(sr, SAMPLE_RATE)(waveform)

        # Only the training/diagnostic modes alter the input before padding.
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

        # Obtain Log Mel spectrogram and normalize spect
        # The checkpoint was trained with these exact feature transforms.
        spec = self.mel_spectrogram(waveform)
        log_spec = self.amplitude_to_db(spec)
        log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-6)
        return log_spec


# Prepare dataset by labeling them.
class RIRSpoofDataset(Dataset):
    def __init__(self, real_dir, spoof_dir, mode="standard"):
        self.files = []
        self.labels = []

        for f in sorted(glob.glob(os.path.join(real_dir, "*.wav"))):
            self.files.append(f)
            self.labels.append(0)  # Recordings with real RIR: Negative

        for f in sorted(glob.glob(os.path.join(spoof_dir, "*.wav"))):
            self.files.append(f)
            self.labels.append(
                1
            )  # Recordings dry speech convolved with RIR: Positive

        self.preprocessor = AudioPreprocessor(mode)

    def __len__(self):
        return len(self.files)

    def _load_and_preprocess(self, path):
        return self.preprocessor(path)

    # used when data is loaded in
    def __getitem__(self, idx):
        log_spec = self._load_and_preprocess(self.files[idx])
        return log_spec, torch.tensor(self.labels[idx], dtype=torch.float32)


# The model itself, it uses a 2D convolutional network using the log_spectogram as input
class RIRSpoofDetector(nn.Module):
    # We might have to tune it
    def __init__(self):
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
            nn.Linear(32, 1),  # final output
        )

    def forward(self, x):
        x = self.convolution_layers(x)
        return self.classifier(x).squeeze(-1)


def speaker_split_indices(dataset, metadata_path, seed=42):
    with open(metadata_path, newline="", encoding="utf-8") as file:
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
    model.eval()
    correct = [0, 0]
    total = [0, 0]
    with torch.no_grad():
        for specs, labels in loader:
            specs, labels = specs.to(device), labels.to(device)
            preds = (torch.sigmoid(model(specs)) >= 0.5).float()
            for label in (0, 1):
                mask = labels == label
                correct[label] += ((preds == labels) & mask).sum().item()
                total[label] += mask.sum().item()
    if not all(total):
        raise ValueError("Evaluation requires both real and spoofed audio.")
    return tuple(correct[i] / total[i] for i in (0, 1))


def train_model(
    train_real,
    train_spoof,
    test_real,
    test_spoof,
    epochs=EPOCHS,
    output=ROOT_DIR / "model" / "rir_spoof_detector_robust.pth",
    initial_weights=None,
):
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
    with metadata_path.open(newline="", encoding="utf-8") as file:
        train_speakers = {row["speaker"] for row in csv.DictReader(file)}
    test_metadata = Path(test_real).parent.parent / "test_metadata.csv"
    with test_metadata.open(newline="", encoding="utf-8") as file:
        test_rows = list(csv.DictReader(file))
    if train_speakers & {row["speaker"] for row in test_rows}:
        raise ValueError("Training and test speakers overlap")
    # Check test metadata against the files, without choosing a validation split.
    if any(
        row.get("noise_partition") not in (None, "", "test")
        for row in test_rows
    ):
        raise ValueError("Test noise partition must be test")
    test_set = RIRSpoofDataset(test_real, test_spoof)
    test_names = [Path(path).name for path in test_set.files]
    expected_names = [
        row[column]
        for row in test_rows
        for column in ("real_file", "spoofed_file")
    ]
    if len(set(test_names)) != len(test_names) or sorted(test_names) != sorted(
        expected_names
    ):
        raise ValueError("Test files do not match test_metadata.csv")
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
        model.train()
        train_loss = 0.0
        for specs, labels in train_loader:
            specs, labels = specs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(specs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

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

    # freeze the weights
    with torch.inference_mode():
        spec = AudioPreprocessor(mode)(audio_path)
        if not torch.isfinite(spec).all() or spec.std().item() == 0:
            raise InvalidAudioError("Audio has no usable spectral variation")

        logit = model(spec.unsqueeze(0).to(model_device))
        score = torch.sigmoid(logit).item()

    if not math.isfinite(score):
        raise RuntimeError("Detector produced a non-finite score")

    return score


# Preserve the original terminal interface for manual testing.
def predict_audio(model, audio_path):
    prob = predict_spoof_score(model, audio_path)
    if prob >= 0.5:
        print(f"Result: POSITIVE (spoofed) | Confidence: {prob * 100:.2f}%")
    else:
        print(f"Result: NEGATIVE (real) | Confidence: {(1 - prob) * 100:.2f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Train the RIR spoofing detector"
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-weights", type=Path)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT_DIR / "model" / "dataset_voices",
    )
    args = parser.parse_args()
    train_model(
        train_real=args.dataset_dir / "train/real",
        train_spoof=args.dataset_dir / "train/spoofed",
        test_real=args.dataset_dir / "test/real",
        test_spoof=args.dataset_dir / "test/spoofed",
        epochs=args.epochs,
        output=args.output,
        initial_weights=args.init_weights,
    )


if __name__ == "__main__":
    main()
