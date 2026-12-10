"""Build paired physical and digitally reverberated VOiCES recordings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from model.config import DATASET_DIR, SAMPLE_RATE, VOICES_DIR, environment_path
from model.rir import create_spoofed, load_audio, load_rir

OUTPUT_DIR = DATASET_DIR


def read_split(voices_dir, split, limit, seed):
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


def prepare_split(recordings, split, voices_dir, output_dir, rirs):
    """Write matched WAV pairs and their source metadata for one split."""

    metadata = []

    real_dir = output_dir / split / "real"
    spoof_dir = output_dir / split / "spoofed"
    real_dir.mkdir(parents=True)
    spoof_dir.mkdir(parents=True)

    print(f"Preparing {split}: {len(recordings)} pairs")

    for pair_id, row in recordings.iterrows():
        speech_path = voices_dir / row["source"]
        speech_room_path = voices_dir / row["filename"]

        source = load_audio(speech_path)
        real = load_audio(speech_room_path)

        # The distant recording defines the target duration.
        target_length = len(real)

        # Report large duration differences; do not silently discard a pair.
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

        real_name = f"real_{pair_id:05d}.wav"
        spoof_name = f"spoof_{pair_id:05d}.wav"

        sf.write(real_dir / real_name, real, SAMPLE_RATE)
        sf.write(spoof_dir / spoof_name, spoofed, SAMPLE_RATE)

        metadata.append(
            {
                "pair_id": pair_id,
                "real_file": real_name,
                "spoofed_file": spoof_name,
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

    pd.DataFrame(metadata).to_csv(
        output_dir / f"{split}_metadata.csv", index=False
    )

    print(f"prep done {split}: {len(metadata)} real + {len(metadata)} spoofed")


def main():
    """Parse preparation options and build the train and test splits."""

    parser = argparse.ArgumentParser(
        description="Prepare matched VOiCES audio pairs"
    )

    parser.add_argument(
        "--voices-dir",
        type=Path,
        default=environment_path("VOICES_DIR", VOICES_DIR),
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--limit-per-split", type=int, help="Maximum pairs in each split"
    )
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.limit_per_split is not None and args.limit_per_split < 1:
        parser.error("--limit-per-split must be positive")
    if args.output_dir.exists():
        parser.error(
            f"Output already exists: {args.output_dir}; choose a new directory"
        )

    train = read_split(
        args.voices_dir, "train", args.limit_per_split, args.seed
    )
    test = read_split(args.voices_dir, "test", args.limit_per_split, args.seed)
    for column in ("source", "speaker"):
        overlap = set(train[column]) & set(test[column])
        print(f"Selected train/test {column} overlap: {len(overlap)}")

    rirs = {}
    prepare_split(train, "train", args.voices_dir, args.output_dir, rirs)
    prepare_split(test, "test", args.voices_dir, args.output_dir, rirs)
    print(f"DONE: dataset saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
