"""Read a pairs.csv file from a named raw dataset."""

import csv
import hashlib
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from model.data.layout import CLEAN, PHYSICAL, DatasetSplit, PairRow
from model.data.splits import check_groups
from model.progress import track
from model.storage import local_file

EXTRA = ("room", "mic", "dataset", "sample_id", "rir_id")


def read_manifest(path: Path) -> dict[str, list[PairRow]]:
    """
    Infer a test-only collection from its rows. Never train on clean pairs.
    """

    splits: dict[str, list[PairRow]] = {"train": [], "test": []}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields):
            raise ValueError("Duplicate manifest column")

        physical = ("real_file", "spoofed_file")
        diagnostic = ("clean_file", "convolved_file")
        clean = bool(set(diagnostic).intersection(fields))
        if clean and set(physical).intersection(fields):
            raise ValueError(
                "Use either clean/convolved or real/spoofed columns"
            )
        left, right = diagnostic if clean else physical
        required = ("split", "speaker", "source", left, right)
        if missing := set(required).difference(fields):
            raise ValueError(f"Missing columns: {sorted(missing)}")

        for line, row in enumerate(reader, 2):
            if None in row or not all(
                (row[key] or "").strip() for key in required
            ):
                raise ValueError(f"Incomplete pair at row {line}")
            values = {
                key: (row.get(key) or "").strip() for key in (*required, *EXTRA)
            }
            split = values.pop("split")
            if split not in splits or (clean and split != "test"):
                raise ValueError(
                    f"Invalid split at row {line}. Clean pairs require test."
                )
            values["real_file"] = values.pop(left)
            values["spoofed_file"] = values.pop(right)
            values["comparison"] = CLEAN if clean else PHYSICAL
            splits[split].append(values)

    if not splits["test"]:
        raise ValueError("Include at least one test pair")
    check_groups(splits["train"], splits["test"])
    if not splits["train"]:
        return {"test": splits["test"]}
    if any(
        not row["room"] or not row["mic"]
        for rows in splits.values()
        for row in rows
    ):
        raise ValueError("Training datasets need room and mic in both splits")
    return splits


def copy_audio(source: Path, target: Path, seen: dict[bytes, Path]) -> None:
    """Preserve WAV files and decode FLACs into the same paired WAV layout."""

    info = sf.info(source)
    if info.format not in {"WAV", "WAVEX", "RF64", "FLAC"} or info.frames < 1:
        raise ValueError(f"Expected a non-empty WAV or FLAC: {source}")

    if info.format == "FLAC":
        # PCM_24 can represent the original 16- or 24-bit samples losslessly.
        with sf.SoundFile(
            target, "w", info.samplerate, info.channels, subtype="PCM_24"
        ) as out:
            for block in sf.blocks(source, blocksize=65536, dtype="int32"):
                out.write(block)
    else:
        shutil.copyfile(source, target)

    # Container headers can differ even when two recordings are identical.
    digest = hashlib.sha256(f"{info.samplerate}/{info.channels}".encode())
    for block in sf.blocks(target, blocksize=65536, dtype="float32"):
        if not np.isfinite(block).all():
            raise ValueError(f"Invalid audio samples: {source}")
        digest.update(block.tobytes())

    key = digest.digest()
    if key in seen:
        raise ValueError(f"Repeated audio: {source} and {seen[key]}")
    seen[key] = source


def import_pairs(manifest: Path, output: Path) -> None:
    """
    Resolve filenames relative to the collection, including linked folders.
    """

    seen: dict[bytes, Path] = {}
    for split_name, rows in read_manifest(manifest).items():
        split = DatasetSplit(output, split_name)
        split.create()
        for index, row in enumerate(track(rows, f"Import {split_name}")):
            row["pair_id"] = str(index)
            for column, target in zip(
                ("real_file", "spoofed_file"),
                split.output_pair(index),
                strict=True,
            ):
                source = local_file(manifest.parent, row[column])
                copy_audio(source, target, seen)
                row[column] = target.name
        split.write_pairs(rows)
