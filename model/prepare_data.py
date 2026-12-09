import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import fftconvolve

# We use 16000 Hz samples
# all data we will be using for real recordings and RIRs we use to make spoofed recordings
SAMPLE_RATE = 16000
MODEL_DIR = Path(__file__).resolve().parent
VOICES_DIR = MODEL_DIR.parent / "VOiCES_devkit"
OUTPUT_DIR = MODEL_DIR / "dataset_voices"


# Extract the rirs by taking the transient and reverb tail of the voices dataset RIRs
RIR_START = 1.00
RIR_END = 1.30


# audio loading
def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    # sample rate has to be 16000 hz
    if sr != SAMPLE_RATE:
        raise ValueError("Sample rate must be 16000 Hz")
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    return audio


# load rirs from voices devkit
def load_rir(room, mic, voices_dir=VOICES_DIR):
    directory = voices_dir / "distant-16k" / "room-response" / room / "impulse"

    matches = sorted(directory.glob(f"*-mc{mic:02d}-*.wav"))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one RIR for {room}, mic {mic}; "
            f"found {len(matches)}"
        )

    rir_recording = load_audio(matches[0])

    # obtain the relevant part of the rirs, otherwise we might hear claps
    start = int(RIR_START * SAMPLE_RATE)
    end = int(RIR_END * SAMPLE_RATE)
    if len(rir_recording) < end:
        raise ValueError(f"RIR recording too short: {matches[0]}")
    rir = rir_recording[start:end].copy()

    # make it so the rir signal oscilates nicely with the middle being zero (might have to remove)
    rir -= np.mean(rir)

    # normalize RIR energy
    energy = np.sqrt(np.sum(rir**2))
    if not np.isfinite(energy) or energy <= 1e-8:
        raise ValueError(f"RIR window has no usable energy: {matches[0]}")
    rir /= energy + 1e-8

    return rir


# make
def match_length(audio, target_length):

    if len(audio) > target_length:
        return audio[:target_length]
    if len(audio) < target_length:
        return np.pad(audio, (0, target_length - len(audio)))
    return audio


def create_spoofed(source, rir, target_length, real_audio):
    # create the spoof recording by convolving dry speech with RIRs
    spoofed = fftconvolve(source, rir, mode="full")

    # cut off so we have nice same length examples
    spoofed = match_length(spoofed, target_length)

    # Make it so root mean square (RMS) of both spoofed and real are the same to prevent model to focus on RMS to find if recording is spoofed
    real_rms = np.sqrt(np.mean(real_audio**2))
    spoofed_rms = np.sqrt(np.mean(spoofed**2))

    if (
        not np.isfinite([real_rms, spoofed_rms]).all()
        or min(real_rms, spoofed_rms) <= 1e-8
    ):
        raise ValueError("Cannot match RMS of silent or invalid audio")
    spoofed *= real_rms / spoofed_rms

    # scale audio loudness so model doesnt look at volume (we might have to transfer it to model)
    peak = max(np.max(np.abs(real_audio)), np.max(np.abs(spoofed)))

    # peak sound should not be >= 1.0
    # otherwise scale it
    if peak > 0.99:
        scale = 0.99 / peak
        real_audio = real_audio * scale
        spoofed = spoofed * scale

    return real_audio, spoofed


# load metadata and validate we want to remove distractor
# and other irrelevant data
def read_split(voices_dir, split, limit, seed):
    df = pd.read_csv(voices_dir / "references" / f"{split}_index.csv")

    required = {
        "distractor",
        "source",
        "filename",
        "speaker",
        "room",
        "mic",
        "degrees",
    }

    if missing := required - set(df.columns):
        raise ValueError(f"{split} index missing columns: {sorted(missing)}")

    # only use recordings without distractor noise
    df = df[df["distractor"] == "none"].sample(frac=1, random_state=seed)

    if limit is not None:
        df = df.head(limit)

    if df.empty:
        raise ValueError(f"No usable recordings in {split} index")

    return df.reset_index(drop=True)


# generate data set with real recordings and spoofed recording and match them to speaker and utterance
def prepare_split(df, split, voices_dir, output_dir, rirs):
    metadata = []

    real_dir = output_dir / split / "real"
    spoof_dir = output_dir / split / "spoofed"
    real_dir.mkdir(parents=True)
    spoof_dir.mkdir(parents=True)

    print(f"Preparing {split}: {len(df)} pairs")

    for i, row in df.iterrows():
        # grab dry speech
        speech_path = voices_dir / row["source"]
        # grab speech in room
        speech_room_path = voices_dir / row["filename"]

        source = load_audio(speech_path)
        real = load_audio(speech_room_path)

        # real recording defines the pair duration.
        target_length = len(real)

        # The speech and speech+room recording should have same utterance + length
        if abs(len(source) - target_length) > SAMPLE_RATE * 0.1:
            print(f"Warning: duration does not match for {row['source']}")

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

        real_name = f"real_{i:05d}.wav"
        spoof_name = f"spoof_{i:05d}.wav"

        sf.write(real_dir / real_name, real, SAMPLE_RATE)

        sf.write(spoof_dir / spoof_name, spoofed, SAMPLE_RATE)

        metadata.append(
            {
                "pair_id": i,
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

        if (i + 1) % 100 == 0:
            print(f"{split}: {i + 1}/{len(df)} pairs")

    pd.DataFrame(metadata).to_csv(
        output_dir / f"{split}_metadata.csv", index=False
    )

    print(f"prep done {split}: {len(metadata)} real + {len(metadata)} spoofed")


def main():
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
