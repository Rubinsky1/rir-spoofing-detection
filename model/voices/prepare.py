"""Pair physical room recordings with digitally reverberated source speech."""

import csv
from pathlib import Path

import numpy as np
import soundfile as sf

from model.audio.rir import Waveform, create_spoofed
from model.config import SAMPLE_RATE
from model.data.layout import DatasetSplit, PairRow
from model.data.splits import check_groups
from model.progress import track
from model.storage import local_file, name
from model.voices.recordings import load_audio, load_rir

COLUMNS = {
    "source",
    "filename",
    "speaker",
    "room",
    "mic",
    "degrees",
    "distractor",
}


def read_split(
    root: Path, split: str, limit: int | None, seed: int
) -> list[PairRow]:
    """Start with recordings without background distractors."""

    index = root / "references" / f"{split}_index.csv"
    with index.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if missing := COLUMNS.difference(reader.fieldnames or []):
            raise ValueError(f"{index} missing columns: {sorted(missing)}")
        rows = [row for row in reader if row["distractor"] == "none"]

    if not rows:
        raise ValueError(f"No usable recordings in {index}")

    # This permutation matches the order used in our first VOiCES runs.
    order = np.random.RandomState(seed).permutation(len(rows))
    selected = [rows[i] for i in order[:limit]]
    if any(not (row[key] or "").strip() for row in selected for key in COLUMNS):
        raise ValueError(f"Incomplete VOiCES row in {index}")
    return selected


def prepare_split(
    rows: list[PairRow],
    target: DatasetSplit,
    root: Path,
    responses: dict[tuple[str, int], Waveform],
) -> None:
    """Match the duration and average level of each physical recording."""

    target.create()
    metadata = []
    mismatches = []
    for index, row in enumerate(track(rows, f"Prepare {target.name}")):
        speech = load_audio(local_file(root, row["source"]))
        recording = load_audio(local_file(root, row["filename"]))
        if abs(len(speech) - len(recording)) > SAMPLE_RATE * 0.1:
            mismatches.append(row["source"])

        key = (name(row["room"]), int(row["mic"]))
        if key not in responses:
            responses[key] = load_rir(*key, voices_dir=root)
        real, spoofed = create_spoofed(
            speech, responses[key], len(recording), recording
        )

        left, right = target.output_pair(index)
        sf.write(left, real, SAMPLE_RATE)
        sf.write(right, spoofed, SAMPLE_RATE)
        metadata.append(
            {
                "pair_id": index,
                "real_file": left.name,
                "spoofed_file": right.name,
                "source": row["source"],
                "recording": row["filename"],
                "speaker": row["speaker"],
                "room": row["room"],
                "mic": row["mic"],
                "degrees": row["degrees"],
                "real_duration": len(real) / SAMPLE_RATE,
                "real_rms": float(np.sqrt(np.mean(real**2))),
                "spoofed_rms": float(np.sqrt(np.mean(spoofed**2))),
            }
        )

    for filename in mismatches:
        print(f"Duration mismatch over 100 ms: {filename}")

    target.write_pairs(metadata)


def prepare_dataset(
    voices_dir: Path, output_dir: Path, limit: int | None = None, seed: int = 42
) -> None:
    """Check speaker separation before creating thousands of WAVs."""

    rows = {
        split: read_split(voices_dir, split, limit, seed)
        for split in ("train", "test")
    }
    check_groups(rows["train"], rows["test"])
    responses: dict[tuple[str, int], Waveform] = {}
    for split, pairs in rows.items():
        prepare_split(
            pairs, DatasetSplit(output_dir, split), voices_dir, responses
        )
