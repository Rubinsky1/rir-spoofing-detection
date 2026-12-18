"""Load recordings in a stable order and check speaker separation."""

from pathlib import Path

import torch
from torch.utils.data import Dataset

from model.audio.preprocessing import AudioPreprocessor
from model.data.layout import DatasetSplit, PairRow
from model.data.splits import validation_speakers

# A single training example contains a spectrogram and its class label.
Example = tuple[torch.Tensor, torch.Tensor]


def wav_files(directory: Path) -> list[Path]:
    """Keep the original ordering so the same indices work in every mode."""

    return sorted(
        (
            path
            for path in directory.glob("*.wav")
            if not path.name.startswith(".")
        ),
        key=str,
    )


class RIRSpoofDataset(Dataset[Example]):
    """Read each WAV only when PyTorch requests that example."""

    def __init__(self, split: DatasetSplit, mode: str = "standard") -> None:
        """List real recordings (0) before spoofed recordings (1)."""

        real = wav_files(split.real)
        spoofed = wav_files(split.spoofed)
        self.files = real + spoofed
        self.labels = [0] * len(real) + [1] * len(spoofed)
        self.preprocessor = AudioPreprocessor(mode)

    def __len__(self) -> int:
        """Count recordings, including both members of every pair."""

        return len(self.files)

    def __getitem__(self, idx: int) -> Example:
        """Convert one recording and its label to tensors for the network."""

        features = self.preprocessor(self.files[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return features, label


def check_files(dataset: RIRSpoofDataset, rows: list[PairRow]) -> None:
    """Check that the CSV assigns each WAV to the correct class exactly once."""

    for label, column in enumerate(("real_file", "spoofed_file")):
        expected = sorted(row[column] for row in rows)
        actual = sorted(
            path.name
            for path, target in zip(dataset.files, dataset.labels)
            if target == label
        )
        if expected != actual:
            raise ValueError(f"WAV files do not match the {column} column")


def speaker_split_indices(
    dataset: RIRSpoofDataset, rows: list[PairRow]
) -> tuple[list[int], list[int]]:
    """Keep every recording of a speaker on the same side of the split."""

    check_files(dataset, rows)
    speakers_by_file: dict[str, str] = {}
    for row in rows:
        for column in ("real_file", "spoofed_file"):
            name = row[column]
            if name in speakers_by_file:
                raise ValueError(f"Duplicate filename in metadata: {name}")
            speakers_by_file[name] = row["speaker"]

    val_speakers = validation_speakers(speakers_by_file.values())
    for row in rows:
        partition = row.get("noise_partition")
        expected = "validation" if row["speaker"] in val_speakers else "train"
        if partition and partition != expected:
            raise ValueError("Noise partition does not match speaker split")

    train_indices: list[int] = []
    val_indices: list[int] = []
    for index, path in enumerate(dataset.files):
        if speakers_by_file[path.name] in val_speakers:
            val_indices.append(index)
        else:
            train_indices.append(index)

    return train_indices, val_indices


def validate_test_split(train_rows: list[PairRow], test: DatasetSplit) -> None:
    """Reject test examples that reuse training speakers or background noise."""

    rows = test.read_pairs("speaker")
    train_speakers = {row["speaker"] for row in train_rows}
    if train_speakers & {row["speaker"] for row in rows}:
        raise ValueError("Training and test speakers overlap")
    if any(
        row.get("noise_partition") not in (None, "", "test") for row in rows
    ):
        raise ValueError("Test noise partition must be test")

    check_files(RIRSpoofDataset(test), rows)
