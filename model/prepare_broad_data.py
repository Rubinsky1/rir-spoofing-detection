import argparse
import csv
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import fftconvolve

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 16000
NOISE_TYPES = ("babb", "musi", "tele")
PARTITIONS = {"train": (0.0, 0.6), "validation": (0.6, 0.8), "test": (0.8, 1.0)}
RIR_START = 1.00
RIR_END = 1.30


def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"Sample rate must be {SAMPLE_RATE} Hz: {path}")
    return audio


def load_rir(voices_dir, room, mic):
    folder = voices_dir / "distant-16k" / "room-response" / room / "impulse"
    matches = list(folder.glob(f"*-mc{mic:02d}-*.wav"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one RIR for {room}, mic {mic}; found {len(matches)}"
        )
    recording = load_audio(matches[0])
    rir = recording[int(RIR_START * SAMPLE_RATE):int(RIR_END * SAMPLE_RATE)].copy()
    rir -= np.mean(rir)
    rir /= np.sqrt(np.sum(rir ** 2)) + 1e-8
    return rir


def create_spoofed(source, rir, target_length, real_audio):
    spoofed = fftconvolve(source, rir, mode="full")
    if len(spoofed) > target_length:
        spoofed = spoofed[:target_length]
    elif len(spoofed) < target_length:
        spoofed = np.pad(spoofed, (0, target_length - len(spoofed)))
    real_rms = np.sqrt(np.mean(real_audio ** 2))
    spoofed_rms = np.sqrt(np.mean(spoofed ** 2))
    spoofed *= real_rms / spoofed_rms
    peak = max(np.max(np.abs(real_audio)), np.max(np.abs(spoofed)))
    if peak > 0.99:
        scale = 0.99 / peak
        real_audio = real_audio * scale
        spoofed = spoofed * scale
    return real_audio, spoofed


def build_base_dataset(voices_dir, output_dir):
    voices_dir, output_dir = Path(voices_dir), Path(output_dir)
    indexes = {}
    for split in ("train", "test"):
        index_path = voices_dir / "references" / f"{split}_index.csv"
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing {index_path}. Extract the complete VOiCES devkit.")
        frame = pd.read_csv(index_path)
        indexes[split] = frame[frame["distractor"] == "none"].copy()

    rirs = {(room, mic): load_rir(voices_dir, room, mic)
            for room in ("rm1", "rm2", "rm3", "rm4") for mic in (1, 5)}
    for split, frame in indexes.items():
        frame = frame.sample(frac=1).reset_index(drop=True)
        real_dir, spoof_dir = output_dir / split / "real", output_dir / split / "spoofed"
        real_dir.mkdir(parents=True)
        spoof_dir.mkdir(parents=True)
        metadata = []
        print(f"Preparing {split}: {len(frame)} pairs", flush=True)
        for i, row in frame.iterrows():
            source = load_audio(voices_dir / row["source"])
            real = load_audio(voices_dir / row["filename"])
            target_length = len(real)
            if abs(len(source) - target_length) > SAMPLE_RATE * 0.1:
                print(f"Warning: duration does not match for {row['source']}")
            real, spoofed = create_spoofed(
                source, rirs[(row["room"], int(row["mic"]))], target_length, real
            )
            real_name, spoof_name = f"real_{i:05d}.wav", f"spoof_{i:05d}.wav"
            sf.write(real_dir / real_name, real, SAMPLE_RATE)
            sf.write(spoof_dir / spoof_name, spoofed, SAMPLE_RATE)
            metadata.append({
                "pair_id": i,
                "real_file": real_name,
                "spoofed_file": spoof_name,
                "source": row["source"],
                "speaker": row["speaker"],
                "room": row["room"],
                "mic": row["mic"],
                "degrees": row["degrees"],
                "real_duration": target_length / SAMPLE_RATE,
                "real_rms": float(np.sqrt(np.mean(real ** 2))),
                "spoofed_rms": float(np.sqrt(np.mean(spoofed ** 2))),
            })
            if (i + 1) % 100 == 0:
                print(f"{split}: {i + 1}/{len(frame)} pairs", flush=True)
        pd.DataFrame(metadata).to_csv(output_dir / f"{split}_metadata.csv", index=False)


def validation_speakers(speakers, seed=42):
    speakers = sorted(set(str(speaker) for speaker in speakers))
    if len(speakers) < 2:
        raise ValueError("At least two speakers are needed for training and validation.")
    shuffled = np.random.default_rng(seed).permutation(speakers)
    return set(shuffled[:max(1, len(speakers) // 5)])


def read_metadata(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No metadata rows in {path}")
    return rows


def noise_bounds(frames, partition):
    start, end = PARTITIONS[partition]
    return int(frames * start), int(frames * end)


def read_noise(path, length, partition, rng):
    with sf.SoundFile(path) as file:
        if file.samplerate != SAMPLE_RATE or file.channels != 1:
            raise ValueError(f"Expected mono {SAMPLE_RATE} Hz noise: {path}")
        start, end = noise_bounds(len(file), partition)
        if end - start < length:
            raise ValueError(f"Noise partition {partition} is too short: {path}")
        for _ in range(10):
            offset = int(rng.integers(start, end - length + 1))
            file.seek(offset)
            audio = file.read(length, dtype="float32")
            if np.sqrt(np.mean(audio ** 2)) > 1e-8:
                return audio, offset
    raise ValueError(f"Could not find non-silent noise in {path} ({partition})")


def mix_pair(real, spoofed, noise, snr_db):
    real_rms = np.sqrt(np.mean(real ** 2))
    noise_rms = np.sqrt(np.mean(noise ** 2))
    if real_rms <= 1e-8 or noise_rms <= 1e-8:
        raise ValueError("Cannot mix silent speech or noise.")
    scaled_noise = noise * (real_rms / noise_rms) * 10 ** (-snr_db / 20)
    mixed_real, mixed_spoof = real + scaled_noise, spoofed + scaled_noise
    peak = max(np.max(np.abs(mixed_real)), np.max(np.abs(mixed_spoof)))
    if peak > 0.99:
        scale = 0.99 / peak
        mixed_real *= scale
        mixed_spoof *= scale
    return mixed_real, mixed_spoof


def build_broad_dataset(input_dir, noise_dir, output_dir, seed=42):
    input_dir, noise_dir, output_dir = Path(input_dir), Path(noise_dir), Path(output_dir)
    rows_by_split = {split: read_metadata(input_dir / f"{split}_metadata.csv")
                     for split in ("train", "test")}
    train_speakers = {row["speaker"] for row in rows_by_split["train"]}
    test_speakers = {row["speaker"] for row in rows_by_split["test"]}
    if train_speakers & test_speakers:
        raise ValueError("Training and test metadata contain the same speakers.")
    val_speakers = validation_speakers(train_speakers, seed=42)
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=False)

    for split, rows in rows_by_split.items():
        real_dir, spoof_dir = output_dir / split / "real", output_dir / split / "spoofed"
        real_dir.mkdir(parents=True)
        spoof_dir.mkdir(parents=True)
        metadata = []
        for row in rows:
            real_path = input_dir / split / "real" / row["real_file"]
            spoof_path = input_dir / split / "spoofed" / row["spoofed_file"]
            real, real_sr = sf.read(real_path, dtype="float32")
            spoof, spoof_sr = sf.read(spoof_path, dtype="float32")
            if real_sr != SAMPLE_RATE or spoof_sr != SAMPLE_RATE or real.ndim != 1 or spoof.ndim != 1 or len(real) != len(spoof) or not len(real):
                raise ValueError(f"Expected a matching non-empty mono {SAMPLE_RATE} Hz pair: {real_path}, {spoof_path}")
            partition = "test" if split == "test" else ("validation" if row["speaker"] in val_speakers else "train")
            for kind in ("none", *NOISE_TYPES):
                index = len(metadata)
                real_name, spoof_name = f"real_{index:05d}.wav", f"spoof_{index:05d}.wav"
                item = dict(row)
                item.update({
                    "original_pair_id": row["pair_id"],
                    "pair_id": index,
                    "real_file": real_name,
                    "spoofed_file": spoof_name,
                    "background": kind,
                    "noise_partition": "",
                    "noise_start_sample": "",
                    "noise_snr_db": "",
                })
                if kind == "none":
                    shutil.copyfile(real_path, real_dir / real_name)
                    shutil.copyfile(spoof_path, spoof_dir / spoof_name)
                else:
                    pattern = f"*-mc{int(row['mic']):02d}-*.wav"
                    matches = list((noise_dir / row["room"] / kind).glob(pattern))
                    if len(matches) != 1:
                        raise FileNotFoundError(f"Expected exactly one {kind} noise file for {row['room']} mic {row['mic']}; found {len(matches)}")
                    noise, offset = read_noise(matches[0], len(real), partition, rng)
                    snr = float(rng.uniform(5, 20))
                    mixed_real, mixed_spoof = mix_pair(real, spoof, noise, snr)
                    sf.write(real_dir / real_name, mixed_real, SAMPLE_RATE)
                    sf.write(spoof_dir / spoof_name, mixed_spoof, SAMPLE_RATE)
                    item.update({
                        "real_rms": float(np.sqrt(np.mean(mixed_real ** 2))),
                        "spoofed_rms": float(np.sqrt(np.mean(mixed_spoof ** 2))),
                        "noise_partition": partition,
                        "noise_start_sample": offset,
                        "noise_snr_db": snr,
                    })
                metadata.append(item)
            if len(metadata) % 400 == 0:
                print(f"{split}: {len(metadata)} pairs", flush=True)
        with (output_dir / f"{split}_metadata.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=metadata[0].keys())
            writer.writeheader()
            writer.writerows(metadata)
        print(f"{split}: saved {len(metadata)} pairs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a broad dataset from the VOiCES devkit.")
    parser.add_argument("--voices-dir", type=Path, default=ROOT_DIR / "VOiCES_devkit")
    parser.add_argument("--input-dir", type=Path, help="Reuse an existing dataset of real and spoofed pairs.")
    parser.add_argument("--noise-dir", type=Path, help="Background recordings (defaults to the VOiCES devkit).")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "dataset_voices_broad")
    args = parser.parse_args()
    noise_dir = args.noise_dir or args.voices_dir / "distant-16k" / "distractors"
    if args.input_dir is not None:
        build_broad_dataset(args.input_dir, noise_dir, args.output_dir)
    else:
        if args.output_dir.exists():
            raise FileExistsError(f"Output directory already exists: {args.output_dir}")
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="rir_base_", dir=args.output_dir.parent) as directory:
            build_base_dataset(args.voices_dir, directory)
            build_broad_dataset(directory, noise_dir, args.output_dir)
