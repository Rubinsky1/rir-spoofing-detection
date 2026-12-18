"""Build paired physical and digitally reverberated VOiCES recordings."""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from model.audio.rir import Waveform, create_spoofed
from model.config import SAMPLE_RATE
from model.data.layout import DatasetSplit
from model.voices.recordings import load_audio, load_rir

RirCache = dict[tuple[str, int], Waveform]


def read_split(
    voices_dir: Path, split: str, limit: int | None, seed: int
) -> pd.DataFrame:
    """Select clean recordings in a reproducibly shuffled order."""

    recordings = pd.read_csv(voices_dir / "references" / f"{split}_index.csv")

    required = {
        "distractor",
        "source",
        "filename",
        "speaker",
        "room",
        "mic",
        "degrees",
    }

    if missing := required - set(recordings.columns):
        raise ValueError(f"{split} index missing columns: {sorted(missing)}")

    # Use recordings without distractor noise.
    recordings = recordings[recordings["distractor"] == "none"].sample(
        frac=1, random_state=seed
    )

    if limit is not None:
        recordings = recordings.head(limit)

    if recordings.empty:
        raise ValueError(f"No usable recordings in {split} index")

    return recordings.reset_index(drop=True)


def prepare_split(
    recordings: pd.DataFrame,
    target: DatasetSplit,
    voices_dir: Path,
    rirs: RirCache,
) -> None:
    """Write matched WAV pairs and their source metadata for one split."""

    metadata = []

    split = target.name
    target.create()

    print(f"Preparing {split}: {len(recordings)} pairs")

    for pair_id, row in recordings.iterrows():
        speech_path = voices_dir / row["source"]
        speech_room_path = voices_dir / row["filename"]

        source = load_audio(speech_path)
        real = load_audio(speech_room_path)

        # The distant recording defines the target duration.
        target_length = len(real)

        # Keep the pair but flag a mismatch larger than 100 ms.
        if abs(len(source) - target_length) > SAMPLE_RATE * 0.1:
            print(f"Warning: duration does not match for {row['source']}")

        # Reuse the same measured RIR for each room/microphone combination.
        key = (row["room"], int(row["mic"]))
        if key not in rirs:
            rirs[key] = load_rir(*key, voices_dir=voices_dir)
        rir = rirs[key]

        try:
            real, spoofed = create_spoofed(source, rir, target_length, real)
        except ValueError as exc:
            raise ValueError(
                f"Cannot prepare {speech_room_path}: {exc}"
            ) from exc

        real_path, spoof_path = target.output_pair(pair_id)
        sf.write(real_path, real, SAMPLE_RATE)
        sf.write(spoof_path, spoofed, SAMPLE_RATE)

        metadata.append(
            {
                "pair_id": pair_id,
                "real_file": real_path.name,
                "spoofed_file": spoof_path.name,
                "source": row["source"],
                "recording": row["filename"],
                "speaker": row["speaker"],
                "room": row["room"],
                "mic": row["mic"],
                "degrees": row["degrees"],
                "real_duration": target_length / SAMPLE_RATE,
                "real_rms": float(np.sqrt(np.mean(real**2))),
                "spoofed_rms": float(np.sqrt(np.mean(spoofed**2))),
            }
        )

        if (pair_id + 1) % 100 == 0:
            print(f"{split}: {pair_id + 1}/{len(recordings)} pairs")

    pd.DataFrame(metadata).to_csv(target.metadata, index=False)

    print(f"prep done {split}: {len(metadata)} real + {len(metadata)} spoofed")


def prepare_dataset(
    voices_dir: Path, output_dir: Path, limit: int | None = None, seed: int = 42
) -> None:
    """Build the training and test pairs using the same selection settings."""

    if limit is not None and limit < 1:
        raise ValueError("The pair limit must be positive")
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")

    train = read_split(voices_dir, "train", limit, seed)
    test = read_split(voices_dir, "test", limit, seed)
    for column in ("source", "speaker"):
        overlap = set(train[column]) & set(test[column])
        print(f"Selected train/test {column} overlap: {len(overlap)}")

    rirs: RirCache = {}
    prepare_split(train, DatasetSplit(output_dir, "train"), voices_dir, rirs)
    prepare_split(test, DatasetSplit(output_dir, "test"), voices_dir, rirs)
    print(f"DONE: dataset saved to: {output_dir}")
