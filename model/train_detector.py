import glob
import os
import argparse
import csv
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
import torchaudio

#sound data sample configs
SAMPLE_RATE = 16000
DURATION = 4  # seconds
NUM_SAMPLES = SAMPLE_RATE * DURATION
ROOT_DIR = Path(__file__).resolve().parent.parent

#Model configs
BATCH_SIZE = 16
EPOCHS = 15
#This model has been tested on an RTX 4070 laptop GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def validation_speakers(speakers, seed=42):
  speakers = sorted(set(str(speaker) for speaker in speakers))
  if len(speakers) < 2:
    raise ValueError("At least two speakers are needed for training and validation.")
  shuffled = np.random.default_rng(seed).permutation(speakers)
  return set(shuffled[:max(1, len(speakers) // 5)])


# Preprare dataset by labeling them
class RIRSpoofDataset(Dataset):

  def __init__(self, real_dir, spoof_dir, mode="standard"):
    if mode not in ("standard", "augment", "short", "leading_silence"):
      raise ValueError(f"Unknown preprocessing mode: {mode}")
    self.mode = mode
    self.files = []
    self.labels = []

    for f in sorted(glob.glob(os.path.join(real_dir, "*.wav"))):
      self.files.append(f)
      self.labels.append(0)  # Recordings with real RIR: Negative

    for f in sorted(glob.glob(os.path.join(spoof_dir, "*.wav"))):
      self.files.append(f)
      self.labels.append(1)  # Recordings dry speech convolved with RIR (Spoofed): Positive


    #set up mel spectogram
    self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=64
    )
    self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

  def __len__(self):
    return len(self.files)

 #preprocessing data: obtain the log-mel spectogram
  def _load_and_preprocess(self, path):

    audio, sr = sf.read(path, dtype="float32")
    if audio.size == 0:
      raise ValueError(f"Audio file is empty: {path}")
    if not np.any(audio):
      raise ValueError(f"Audio file contains only silence: {path}")
    if audio.ndim > 1:
      audio = np.mean(audio, axis=1)

    waveform = torch.from_numpy(audio).unsqueeze(0)

    #if sample rate is not 16000 HZ resample (can be excluded if all data is already 16000 HZ)
    if sr != SAMPLE_RATE:
      waveform = torchaudio.transforms.Resample(sr, SAMPLE_RATE)(waveform)

    if self.mode == "augment":
      variant = torch.randint(0, 4, ()).item()
      start = torch.randint(0, max(1, waveform.shape[1] - NUM_SAMPLES + 1), ()).item()
      waveform = waveform[:, start:start + NUM_SAMPLES]
      if variant in (1, 3):
        length = torch.randint(int(1.5 * SAMPLE_RATE), int(3.5 * SAMPLE_RATE) + 1, ()).item()
        waveform = waveform[:, :length]
      if variant in (2, 3):
        prefix = torch.randint(int(0.25 * SAMPLE_RATE), SAMPLE_RATE + 1, ()).item()
        waveform = torch.nn.functional.pad(waveform, (prefix, 0))
    elif self.mode == "short":
      waveform = waveform[:, :int(2.3 * SAMPLE_RATE)]
    elif self.mode == "leading_silence":
      waveform = torch.nn.functional.pad(waveform, (SAMPLE_RATE, 0))

    #pad the data to duration size (4 seconds) with zeroes
    if waveform.shape[1] < NUM_SAMPLES:
      pad_amount = NUM_SAMPLES - waveform.shape[1]
      waveform = torch.nn.functional.pad(waveform, (0, pad_amount))
    else:
      #if it has too much samples (longer than duration), cut it off
      waveform = waveform[:, :NUM_SAMPLES]

    if self.mode == "standard" and not torch.any(waveform):
      raise ValueError(f"The first {DURATION} seconds contain only silence: {path}")

    if self.mode == "augment" and torch.rand(()).item() < 0.5:
      rms = waveform.square().mean().sqrt()
      snr_db = 15 + torch.rand(()).item() * 25
      waveform = waveform + torch.randn_like(waveform) * rms * 10 ** (-snr_db / 20)

    #Obtain Log Mel spectrogram and normalize spect
    spec = self.mel_spectrogram(waveform)
    log_spec = self.amplitude_to_db(spec)
    log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-6)
    return log_spec

  #used when data is loaded in
  def __getitem__(self, idx):
    log_spec = self._load_and_preprocess(self.files[idx])
    return log_spec, torch.tensor(self.labels[idx], dtype=torch.float32)


# The model itself, it uses a 2D convolutional network using the log_spectogram as input 
class RIRSpoofDetector(nn.Module):
  #We might have to tune it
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
        nn.Linear(32, 1),  #final output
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
  if len(set(file_names)) != len(file_names) or set(file_names) != set(speakers_by_file):
    raise ValueError("Training files do not match train_metadata.csv.")
  val_speakers = validation_speakers(speakers_by_file.values(), seed)
  train_indices = [i for i, name in enumerate(file_names) if speakers_by_file[name] not in val_speakers]
  val_indices = [i for i, name in enumerate(file_names) if speakers_by_file[name] in val_speakers]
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


def train_model(train_real, train_spoof, test_real, test_spoof,
                epochs=EPOCHS, output=ROOT_DIR / "rir_spoof_detector_robust.pth",
                initial_weights=None):
  if epochs < 1:
    raise ValueError("epochs must be at least 1")
  torch.manual_seed(42)
  train_set = RIRSpoofDataset(train_real, train_spoof, mode="augment")
  metadata_path = Path(train_real).parent.parent / "train_metadata.csv"
  train_indices, val_indices = speaker_split_indices(train_set, metadata_path)
  modes = ("standard", "short", "leading_silence")
  val_loaders = {
      mode: DataLoader(Subset(RIRSpoofDataset(train_real, train_spoof, mode=mode), val_indices),
                       batch_size=BATCH_SIZE, shuffle=False)
      for mode in modes
  }

  print(
      f"Training: {len(train_indices)} wavs; validation: {len(val_indices)} wavs"
      f" per condition (device: {device})"
  )

  train_loader = DataLoader(Subset(train_set, train_indices), batch_size=BATCH_SIZE, shuffle=True)

  model = RIRSpoofDetector().to(device)
  if initial_weights is not None:
    print("Initial checkpoint provenance may affect the independence of the test results.")
    model.load_state_dict(torch.load(initial_weights, map_location=device, weights_only=True))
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

    results = {mode: evaluate(model, loader) for mode, loader in val_loaders.items()}
    val_acc = sum(sum(scores) for scores in results.values()) / (2 * len(results))
    detail = " | ".join(f"{mode}: real {real:.1%}, spoof {spoof:.1%}"
                        for mode, (real, spoof) in results.items())
    print(f"Epoch {epoch+1:02d}/{epochs} | Loss: {train_loss/len(train_loader):.4f}"
          f" | Validation: {detail}", flush=True)

    if val_acc > best_acc:
      best_acc = val_acc
      torch.save(model.state_dict(), output)

  model.load_state_dict(torch.load(output, map_location=device, weights_only=True))
  print(f"Best validation balanced accuracy: {best_acc:.2%}. Saved to {output}")
  for mode in modes:
    test_set = RIRSpoofDataset(test_real, test_spoof, mode=mode)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    real, spoof = evaluate(model, test_loader)
    print(f"Test {mode}: real {real:.1%}, spoof {spoof:.1%}", flush=True)
  return model


#used for testing the model out after training 
def predict_audio(model, audio_path):
  model.eval()
  dataset_helper = RIRSpoofDataset(".", ".")
  spec = dataset_helper._load_and_preprocess(audio_path).unsqueeze(0).to(device)

  #freeze the weights
  with torch.no_grad():
    logit = model(spec)
    prob = torch.sigmoid(logit).item()

  #TODO tune this
  if prob >= 0.5:
    print(f"Result: POSITIVE (spoofed) | Confidence: {prob*100:.2f}%")
  else:
    print(f"Result: NEGATIVE (real) | Confidence: {(1-prob)*100:.2f}%")


def parse_args():
  parser = argparse.ArgumentParser(description="Train and evaluate the RIR spoofing detector.")
  parser.add_argument("--epochs", type=int, default=EPOCHS)
  parser.add_argument("--output", type=Path, default=ROOT_DIR / "rir_spoof_detector_robust.pth")
  parser.add_argument("--init-weights", type=Path)
  parser.add_argument("--dataset-dir", type=Path, default=ROOT_DIR / "dataset_voices_broad")
  return parser.parse_args()


if __name__ == "__main__":
  args = parse_args()
  train_model(
      train_real=args.dataset_dir / "train/real",
      train_spoof=args.dataset_dir / "train/spoofed",
      test_real=args.dataset_dir / "test/real",
      test_spoof=args.dataset_dir / "test/spoofed",
      epochs=args.epochs,
      output=args.output,
      initial_weights=args.init_weights,
  )
