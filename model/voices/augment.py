"""Expand matched VOiCES pairs with shared background noise."""

import csv
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from model.config import SAMPLE_RATE
from model.data.layout import DatasetSplit
from model.data.splits import validation_speakers

NOISE_TYPES = ("babb", "musi", "tele")
PARTITIONS = {"train": (0.0, 0.6), "validation": (0.6, 0.8), "test": (0.8, 1.0)}


def noise_bounds(frames, partition):
    """Convert a noise partition to sample offsets."""

    start, end = PARTITIONS[partition]
    return int(frames * start), int(frames * end)


def read_noise(path, length, partition, rng):
    """Choose a non-silent segment inside the assigned noise partition."""

    with sf.SoundFile(path) as file:
        if file.samplerate != SAMPLE_RATE or file.channels != 1:
            raise ValueError(f"Expected mono {SAMPLE_RATE} Hz noise: {path}")
        start, end = noise_bounds(len(file), partition)
        if end - start < length:
            raise ValueError(
                f"Noise partition {partition} is too short: {path}"
            )

        # Retry when a randomly selected segment is silent.
        for _ in range(10):
            offset = int(rng.integers(start, end - length + 1))
            file.seek(offset)
            audio = file.read(length, dtype="float32")
            if np.isfinite(audio).all() and np.sqrt(np.mean(audio**2)) > 1e-8:
                return audio, offset
    raise ValueError(f"Could not find non-silent noise in {path} ({partition})")


def mix_pair(real, spoofed, noise, snr_db):
    """Mix the same noise into both recordings at a reference SNR."""

    real_rms = np.sqrt(np.mean(real**2))
    noise_rms = np.sqrt(np.mean(noise**2))
    if (
        not np.isfinite([real_rms, noise_rms]).all()
        or min(real_rms, noise_rms) <= 1e-8
    ):
        raise ValueError("Cannot mix silent speech or noise.")

    scaled_noise = noise * (real_rms / noise_rms) * 10 ** (-snr_db / 20)
    mixed_real, mixed_spoof = real + scaled_noise, spoofed + scaled_noise

    # Apply one clipping-prevention gain to the whole pair.
    peak = max(np.max(np.abs(mixed_real)), np.max(np.abs(mixed_spoof)))
    if peak > 0.99:
        scale = 0.99 / peak
        mixed_real *= scale
        mixed_spoof *= scale

    return mixed_real, mixed_spoof


def read_pair(real_path, spoof_path):
    """Read and validate the two recordings before mixing them."""

    real, real_sr = sf.read(real_path, dtype="float32")
    spoofed, spoof_sr = sf.read(spoof_path, dtype="float32")

    if (
        real_sr != SAMPLE_RATE
        or spoof_sr != SAMPLE_RATE
        or real.ndim != 1
        or spoofed.ndim != 1
        or len(real) != len(spoofed)
        or not len(real)
        or not np.isfinite(real).all()
        or not np.isfinite(spoofed).all()
    ):
        raise ValueError(
            f"Expected a matching non-empty mono {SAMPLE_RATE} Hz pair: "
            f"{real_path}, {spoof_path}"
        )

    return real, spoofed


def find_noise(noise_dir, room, mic, kind):
    """Find the distractor recording for this room and microphone."""

    pattern = f"*-mc{int(mic):02d}-*.wav"
    matches = list((noise_dir / room / kind).glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {kind} noise file for {room} mic {mic}; "
            f"found {len(matches)}"
        )

    return matches[0]


def write_variant(
    row, index, kind, partition, input_paths, target, audio, noise_dir, rng
):
    """Write one pair variant and return its provenance metadata."""

    real_path, spoof_path = input_paths
    real_output, spoof_output = target.output_pair(index)
    real, spoofed = audio
    item = dict(row)
    item.update(
        {
            "original_pair_id": row["pair_id"],
            "pair_id": index,
            "real_file": real_output.name,
            "spoofed_file": spoof_output.name,
            "background": kind,
            "noise_partition": "",
            "noise_start_sample": "",
            "noise_snr_db": "",
        }
    )

    if kind == "none":
        # Copy the original WAVs without decoding and re-encoding them.
        shutil.copyfile(real_path, real_output)
        shutil.copyfile(spoof_path, spoof_output)
        return item

    noise_path = find_noise(noise_dir, row["room"], row["mic"], kind)
    noise, offset = read_noise(noise_path, len(real), partition, rng)
    snr = float(rng.uniform(5, 20))
    mixed_real, mixed_spoof = mix_pair(real, spoofed, noise, snr)

    sf.write(real_output, mixed_real, SAMPLE_RATE)
    sf.write(spoof_output, mixed_spoof, SAMPLE_RATE)
    item.update(
        {
            "real_rms": float(np.sqrt(np.mean(mixed_real**2))),
            "spoofed_rms": float(np.sqrt(np.mean(mixed_spoof**2))),
            "noise_partition": partition,
            "noise_start_sample": offset,
            "noise_snr_db": snr,
        }
    )

    return item


def augment_split(
    split, rows, input_dir, noise_dir, output_dir, val_speakers, rng
):
    """Expand one split while keeping its noise partitions separate."""

    source = DatasetSplit(input_dir, split)
    target = DatasetSplit(output_dir, split)
    target.create()
    metadata = []

    for row in rows:
        real_path = source.real / row["real_file"]
        spoof_path = source.spoofed / row["spoofed_file"]
        audio = read_pair(real_path, spoof_path)

        if split == "test":
            partition = "test"
        else:
            partition = (
                "validation" if row["speaker"] in val_speakers else "train"
            )

        for kind in ("none", *NOISE_TYPES):
            metadata.append(
                write_variant(
                    row,
                    len(metadata),
                    kind,
                    partition,
                    (real_path, spoof_path),
                    target,
                    audio,
                    noise_dir,
                    rng,
                )
            )

        if len(metadata) % 400 == 0:
            print(f"{split}: {len(metadata)} pairs", flush=True)

    with target.metadata.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=metadata[0].keys())
        writer.writeheader()
        writer.writerows(metadata)

    print(f"{split}: saved {len(metadata)} pairs", flush=True)


def build_broad_dataset(input_dir, noise_dir, output_dir, seed=42):
    """Create a new dataset with original and background-noise variants."""

    input_dir = Path(input_dir)
    noise_dir = Path(noise_dir)
    output_dir = Path(output_dir)
    rows_by_split = {
        split: DatasetSplit(input_dir, split).read_pairs(
            "pair_id", "speaker", "room", "mic"
        )
        for split in ("train", "test")
    }

    train_speakers = {row["speaker"] for row in rows_by_split["train"]}
    test_speakers = {row["speaker"] for row in rows_by_split["test"]}
    if train_speakers & test_speakers:
        raise ValueError(
            "Training and test metadata contain the same speakers."
        )

    # Use the training split seed, independently of the noise seed.
    val_speakers = validation_speakers(train_speakers, seed=42)
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=False)

    for split, rows in rows_by_split.items():
        augment_split(
            split, rows, input_dir, noise_dir, output_dir, val_speakers, rng
        )
