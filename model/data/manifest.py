"""Import already paired recordings without a VOiCES installation."""

import csv
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from model.data.layout import CLEAN, PHYSICAL, DatasetSplit, PairRow
from model.data.splits import check_groups, validation_speakers

COLUMNS = ("source", "speaker", "room", "mic", "real_file", "spoofed_file")


EXTRA = ("dataset", "sample_id", "rir_id")


def read_manifest(
    path: Path, test_only: bool = False
) -> dict[str, list[PairRow]]:
    """Read one row per pair and check group membership before copying audio."""

    splits: dict[str, list[PairRow]] = {"train": [], "test": []}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        clean = "clean_file" in fields or "convolved_file" in fields
        if clean and (
            not test_only or "real_file" in fields or "spoofed_file" in fields
        ):
            raise ValueError(
                "Use clean_file and convolved_file only with --test-only and "
                "no real/spoofed columns"
            )
        files = (
            ("clean_file", "convolved_file")
            if clean
            else ("real_file", "spoofed_file")
        )
        required: tuple[str, ...] = ("split", "source", "speaker", *files)
        if not test_only:
            required = ("split", *COLUMNS)
        if missing := set(required).difference(fields):
            raise ValueError(f"Missing manifest columns: {sorted(missing)}")
        if len(set(fields)) != len(fields):
            raise ValueError("Duplicate manifest column")

        for line, row in enumerate(reader, 2):
            values = {key: (row[key] or "").strip() for key in required}
            if None in row or not all(values.values()):
                raise ValueError(f"Invalid manifest row {line}")
            split = values.pop("split")
            if split not in splits:
                raise ValueError(f"Expected train or test at row {line}")
            if test_only:
                if split != "test":
                    raise ValueError(f"--test-only expects test at row {line}")
                for key in ("room", "mic", *EXTRA):
                    values[key] = (row.get(key) or "").strip()
                values["comparison"] = CLEAN if clean else PHYSICAL
                if clean:
                    # Use the same on-disk folders as other prepared datasets.
                    values["real_file"] = values.pop("clean_file")
                    values["spoofed_file"] = values.pop("convolved_file")
            splits[split].append(values)

    if test_only:
        if not splits["test"]:
            raise ValueError("Include at least one test pair")
        check_groups([], splits["test"])
        return {"test": splits["test"]}

    if not all(splits.values()):
        raise ValueError("Include at least one pair in both train and test")
    check_groups(splits["train"], splits["test"])
    validation_speakers(row["speaker"] for row in splits["train"])
    return splits


def copy_audio(source: Path, target: Path, seen: dict[bytes, Path]) -> None:
    """Preserve WAV files and decode FLACs into the same paired WAV layout."""

    info = sf.info(source)
    if info.format not in {"WAV", "WAVEX", "RF64", "FLAC"} or info.frames < 1:
        raise ValueError(f"Expected a non-empty WAV or FLAC: {source}")

    # TODO: Might want to look into additional transcoding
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


def import_pairs(manifest: Path, output: Path, test_only: bool = False) -> None:
    """Publish the dataset only after copying every selected recording."""

    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    splits = read_manifest(manifest, test_only)
    columns: tuple[str, ...] = ("pair_id", *COLUMNS)
    if test_only:
        columns = (*columns, "comparison", *EXTRA)
    seen: dict[bytes, Path] = {}
    output.parent.mkdir(parents=True, exist_ok=True)

    # Keep partial data out of the named output if a later file is missing.
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        for name, rows in splits.items():
            split = DatasetSplit(staging, name)
            split.create()
            with split.metadata.open("x", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=columns)
                writer.writeheader()
                for index, row in enumerate(rows):
                    real, spoofed = split.output_pair(index)
                    copy_audio(manifest.parent / row["real_file"], real, seen)
                    copy_audio(
                        manifest.parent / row["spoofed_file"], spoofed, seen
                    )
                    writer.writerow(
                        {
                            **row,
                            "pair_id": index,
                            "real_file": real.name,
                            "spoofed_file": spoofed.name,
                        }
                    )
        staging.rename(output)

    for name, rows in splits.items():
        print(f"Imported {len(rows)} {name} pairs")
