import glob
import math
import os

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from torch.utils.data import DataLoader, Dataset

# sound data sample configs
SAMPLE_RATE = 16000
DURATION = 4  # seconds
NUM_SAMPLES = SAMPLE_RATE * DURATION

# Model configs
BATCH_SIZE = 16
EPOCHS = 15
# This model has been tested on an RTX 4070 laptop GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class InvalidAudioError(ValueError):
    """Audio cannot be meaningfully processed by the detector."""


class AudioPreprocessor:
    def __init__(self):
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

        # pad the data to duration size (4 seconds) with zeroes
        if waveform.shape[1] < NUM_SAMPLES:
            pad_amount = NUM_SAMPLES - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount))
        else:
            # if it has too much samples (longer than duration), cut it off
            waveform = waveform[:, :NUM_SAMPLES]

        # Obtain Log Mel spectrogram and normalize spect
        # The checkpoint was trained with these exact feature transforms.
        spec = self.mel_spectrogram(waveform)
        log_spec = self.amplitude_to_db(spec)
        log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-6)
        return log_spec


# Prepare dataset by labeling them.
class RIRSpoofDataset(Dataset):
    def __init__(self, real_dir, spoof_dir):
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

        self.preprocessor = AudioPreprocessor()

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


def train_model(train_real, train_spoof, test_real, test_spoof):
    train_set = RIRSpoofDataset(train_real, train_spoof)
    test_set = RIRSpoofDataset(test_real, test_spoof)

    print(
        f"training with: {len(train_set)} wavs , test on {len(test_set)} wavs"
        f" (trained using device:: {device})"
    )

    # We do not have to shuffle, that has already been done on prepare_dataset.py
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

    model = RIRSpoofDetector().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_acc = 0.0

    # let the training begin right now for 15 epochs
    for epoch in range(EPOCHS):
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

        # evaluate on unseen data
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for specs, labels in test_loader:
                specs, labels = specs.to(device), labels.to(device)
                outputs = model(specs)
                preds = (torch.sigmoid(outputs) >= 0.5).float()
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = 100 * correct / total
        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | Loss:"
            f" {train_loss / len(train_loader):.4f} | Test Acc: {val_acc:.2f}%"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "rir_spoof_detector.pth")

    print(f"Klaar! Beste Test Accuracy: {best_acc:.2f}%")
    return model


def predict_spoof_score(model, audio_path):
    """Return the sigmoid spoof score in [0, 1], not a calibrated probability."""

    model.eval()
    model_device = next(model.parameters()).device

    # freeze the weights
    with torch.inference_mode():
        spec = AudioPreprocessor()(audio_path)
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


if __name__ == "__main__":
    trained_model = train_model(
        train_real="dataset_voices/train/real",
        train_spoof="dataset_voices/train/spoofed",
        test_real="dataset_voices/test/real",
        test_spoof="dataset_voices/test/spoofed",
    )
