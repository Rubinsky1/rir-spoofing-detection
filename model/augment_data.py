import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from model.config import SAMPLE_RATE
from model.splits import validation_speakers

NOISE_TYPES = ("babb", "musi", "tele")
PARTITIONS = {"train": (0.0, 0.6), "validation": (0.6, 0.8), "test": (0.8, 1.0)}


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
            raise ValueError(
                f"Noise partition {partition} is too short: {path}"
            )
        for _ in range(10):
            offset = int(rng.integers(start, end - length + 1))
            file.seek(offset)
            audio = file.read(length, dtype="float32")
            if np.isfinite(audio).all() and np.sqrt(np.mean(audio**2)) > 1e-8:
                return audio, offset
    raise ValueError(f"Could not find non-silent noise in {path} ({partition})")


def mix_pair(real, spoofed, noise, snr_db):
    real_rms = np.sqrt(np.mean(real**2))
    noise_rms = np.sqrt(np.mean(noise**2))
    if (
        not np.isfinite([real_rms, noise_rms]).all()
        or min(real_rms, noise_rms) <= 1e-8
    ):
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
    input_dir, noise_dir, output_dir = (
        Path(input_dir),
        Path(noise_dir),
        Path(output_dir),
    )
    rows_by_split = {
        split: read_metadata(input_dir / f"{split}_metadata.csv")
        for split in ("train", "test")
    }
    train_speakers = {row["speaker"] for row in rows_by_split["train"]}
    test_speakers = {row["speaker"] for row in rows_by_split["test"]}
    if train_speakers & test_speakers:
        raise ValueError(
            "Training and test metadata contain the same speakers."
        )
    val_speakers = validation_speakers(train_speakers, seed=42)
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=False)

    for split, rows in rows_by_split.items():
        real_dir, spoof_dir = (
            output_dir / split / "real",
            output_dir / split / "spoofed",
        )
        real_dir.mkdir(parents=True)
        spoof_dir.mkdir(parents=True)
        metadata = []
        for row in rows:
            real_path = input_dir / split / "real" / row["real_file"]
            spoof_path = input_dir / split / "spoofed" / row["spoofed_file"]
            real, real_sr = sf.read(real_path, dtype="float32")
            spoof, spoof_sr = sf.read(spoof_path, dtype="float32")
            if (
                real_sr != SAMPLE_RATE
                or spoof_sr != SAMPLE_RATE
                or real.ndim != 1
                or spoof.ndim != 1
                or len(real) != len(spoof)
                or not len(real)
                or not np.isfinite(real).all()
                or not np.isfinite(spoof).all()
            ):
                raise ValueError(
                    f"Expected a matching non-empty mono {SAMPLE_RATE} Hz pair: {real_path}, {spoof_path}"
                )
            if split == "test":
                partition = "test"
            else:
                partition = (
                    "validation" if row["speaker"] in val_speakers else "train"
                )
            for kind in ("none", *NOISE_TYPES):
                index = len(metadata)
                real_name, spoof_name = (
                    f"real_{index:05d}.wav",
                    f"spoof_{index:05d}.wav",
                )
                item = dict(row)
                item.update(
                    {
                        "original_pair_id": row["pair_id"],
                        "pair_id": index,
                        "real_file": real_name,
                        "spoofed_file": spoof_name,
                        "background": kind,
                        "noise_partition": "",
                        "noise_start_sample": "",
                        "noise_snr_db": "",
                    }
                )
                if kind == "none":
                    shutil.copyfile(real_path, real_dir / real_name)
                    shutil.copyfile(spoof_path, spoof_dir / spoof_name)
                else:
                    pattern = f"*-mc{int(row['mic']):02d}-*.wav"
                    matches = list(
                        (noise_dir / row["room"] / kind).glob(pattern)
                    )
                    if len(matches) != 1:
                        raise FileNotFoundError(
                            f"Expected exactly one {kind} noise file for {row['room']} mic {row['mic']}; found {len(matches)}"
                        )
                    noise, offset = read_noise(
                        matches[0], len(real), partition, rng
                    )
                    snr = float(rng.uniform(5, 20))
                    mixed_real, mixed_spoof = mix_pair(real, spoof, noise, snr)
                    sf.write(real_dir / real_name, mixed_real, SAMPLE_RATE)
                    sf.write(spoof_dir / spoof_name, mixed_spoof, SAMPLE_RATE)
                    item.update(
                        {
                            "real_rms": float(np.sqrt(np.mean(mixed_real**2))),
                            "spoofed_rms": float(
                                np.sqrt(np.mean(mixed_spoof**2))
                            ),
                            "noise_partition": partition,
                            "noise_start_sample": offset,
                            "noise_snr_db": snr,
                        }
                    )
                metadata.append(item)
            if len(metadata) % 400 == 0:
                print(f"{split}: {len(metadata)} pairs", flush=True)
        with (output_dir / f"{split}_metadata.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=metadata[0].keys())
            writer.writeheader()
            writer.writerows(metadata)
        print(f"{split}: saved {len(metadata)} pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Add matched VOiCES background noise"
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--voices-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_broad_dataset(
        args.input_dir,
        args.voices_dir / "distant-16k" / "distractors",
        args.output_dir,
        args.seed,
    )


if __name__ == "__main__":
    main()
