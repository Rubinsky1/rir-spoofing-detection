"""Build paired physical and digitally reverberated VOiCES recordings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import fftconvolve

if __package__:  # TODO: Check this requirement
    from .config import DATASET_DIR, SAMPLE_RATE, VOICES_DIR
else:
    from config import DATASET_DIR, SAMPLE_RATE, VOICES_DIR

OUTPUT_DIR = DATASET_DIR


# Window used to extract the impulse and reverberation tail (seconds).
RIR_START = 1.00
RIR_END = 1.30


def load_audio(path):
    """Read a non-empty mono recording at the dataset sample rate."""

    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != SAMPLE_RATE:
        raise ValueError("Sample rate must be 16000 Hz")
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    return audio


def load_rir(room, mic, voices_dir=VOICES_DIR):
    """Load and energy-normalize the RIR window for a room and microphone."""

    directory = voices_dir / "distant-16k" / "room-response" / room / "impulse"

    matches = sorted(directory.glob(f"*-mc{mic:02d}-*.wav"))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one RIR for {room}, mic {mic}; "
            f"found {len(matches)}"
        )

    rir_recording = load_audio(matches[0])

    # Keep the existing measurement window, rather than the entire recording.
    start = int(RIR_START * SAMPLE_RATE)
    end = int(RIR_END * SAMPLE_RATE)
    if len(rir_recording) < end:
        raise ValueError(f"RIR recording too short: {matches[0]}")
    rir = rir_recording[start:end].copy()

    # Remove the DC offset before normalizing the impulse response.
    rir -= np.mean(rir)

    energy = np.sqrt(np.sum(rir**2))
    if not np.isfinite(energy) or energy <= 1e-8:
        raise ValueError(f"RIR window has no usable energy: {matches[0]}")
    rir /= energy + 1e-8

    return rir


def match_length(audio, target_length):
    """Trim or zero-pad audio to the requested sample count."""

    if len(audio) > target_length:
        return audio[:target_length]
    if len(audio) < target_length:
        return np.pad(audio, (0, target_length - len(audio)))

    return audio


def create_spoofed(source, rir, target_length, real_audio):
    """Convolve source speech with an RIR and match the reference level."""

    spoofed = fftconvolve(source, rir, mode="full")

    spoofed = match_length(spoofed, target_length)

    # Match RMS to reduce loudness as a shortcut for classification.
    real_rms = np.sqrt(np.mean(real_audio**2))
    spoofed_rms = np.sqrt(np.mean(spoofed**2))

    if (
        not np.isfinite([real_rms, spoofed_rms]).all()
        or min(real_rms, spoofed_rms) <= 1e-8
    ):
        raise ValueError("Cannot match RMS of silent or invalid audio")
    spoofed *= real_rms / spoofed_rms

    peak = max(np.max(np.abs(real_audio)), np.max(np.abs(spoofed)))

    # Scale both signals together to avoid clipping.
    if peak > 0.99:
        scale = 0.99 / peak
        real_audio = real_audio * scale
        spoofed = spoofed * scale

    return real_audio, spoofed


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

    parser.add_argument("--voices-dir", type=Path, default=VOICES_DIR)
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
