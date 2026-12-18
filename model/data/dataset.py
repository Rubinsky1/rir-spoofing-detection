"""Training examples and metadata-based dataset separation."""

import csv
from pathlib import Path

import torch
from torch.utils.data import Dataset

from model.audio.preprocessing import AudioPreprocessor
from model.data.splits import validation_speakers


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
