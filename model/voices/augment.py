"""Expand matched VOiCES pairs with shared background noise."""

import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from model.audio.rir import Waveform
from model.config import SAMPLE_RATE
from model.data.layout import DatasetSplit, PairRow
from model.data.splits import validation_speakers
from model.voices.noise import find_noise, mix_pair, read_noise

NOISE_TYPES = ("babb", "musi", "tele")


@dataclass
class OriginalPair:
    """
    Keep the original WAVs and their samples together for all four variants.
    """

    row: PairRow
    real_path: Path
    spoof_path: Path
    real: Waveform
    spoofed: Waveform


def read_pair(source: DatasetSplit, row: PairRow) -> OriginalPair:
    """Read and validate the two recordings before mixing them."""

    real_path = source.real / row["real_file"]
    spoof_path = source.spoofed / row["spoofed_file"]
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

    return OriginalPair(row, real_path, spoof_path, real, spoofed)


def write_variant(
    pair: OriginalPair,
    index: int,
    kind: str,
    partition: str,
    target: DatasetSplit,
    noise_dir: Path,
    rng: np.random.Generator,
) -> dict[str, object]:
    """Write one variant and record the exact noise segment used."""

    real_output, spoof_output = target.output_pair(index)
    row = pair.row
    item: dict[str, object] = dict(row)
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
        shutil.copyfile(pair.real_path, real_output)
        shutil.copyfile(pair.spoof_path, spoof_output)
        return item

    noise_path = find_noise(noise_dir, row["room"], row["mic"], kind)
    noise, offset = read_noise(noise_path, len(pair.real), partition, rng)
    snr = float(rng.uniform(5, 20))
    mixed_real, mixed_spoof = mix_pair(pair.real, pair.spoofed, noise, snr)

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
    rows: list[PairRow],
    source: DatasetSplit,
    target: DatasetSplit,
    noise_dir: Path,
    val_speakers: set[str],
    rng: np.random.Generator,
) -> None:
    """Expand one split while keeping its noise partitions separate."""

    split = source.name
    target.create()
    metadata: list[dict[str, object]] = []

    for row in rows:
        pair = read_pair(source, row)

        if split == "test":
            partition = "test"
        else:
            partition = (
                "validation" if row["speaker"] in val_speakers else "train"
            )

        for kind in ("none", *NOISE_TYPES):
            metadata.append(
                write_variant(
                    pair, len(metadata), kind, partition, target, noise_dir, rng
                )
            )

        if len(metadata) % 400 == 0:
            print(f"{split}: {len(metadata)} pairs", flush=True)

    with target.metadata.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=metadata[0].keys())
        writer.writeheader()
        writer.writerows(metadata)

    print(f"{split}: saved {len(metadata)} pairs", flush=True)


def build_broad_dataset(
    input_dir: Path, voices_dir: Path, output_dir: Path, seed: int = 42
) -> None:
    """Create a new dataset with original and background-noise variants."""

    noise_dir = voices_dir / "distant-16k" / "distractors"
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
            rows,
            DatasetSplit(input_dir, split),
            DatasetSplit(output_dir, split),
            noise_dir,
            val_speakers,
            rng,
        )
