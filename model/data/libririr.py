"""Fetch a few public LibriRIR-100 pairs for a clean speech diagnostic."""

import csv
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from model import storage
from model.progress import track

SERVER = "https://datasets-server.huggingface.co"
DATASET = "mandipgoswami/LibriRIR-100"
COLUMNS = (
    "split",
    "source",
    "speaker",
    "clean_file",
    "convolved_file",
    "dataset",
    "sample_id",
    "rir_id",
)


def download(url: str) -> bytes:
    """Bound each request, including the response with the list of pairs."""

    limit = 2 * 1024 * 1024
    with urlopen(url, timeout=30) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Viewer response exceeds 2 MiB")
    return data


def write_sample(folder: Path, limit: int, offset: int) -> Path:
    """Translate viewer rows into the same CSV a local collection would use."""

    query = urlencode(
        {
            "dataset": DATASET,
            "config": "default",
            "split": "validation",
            "offset": offset,
            "length": limit,
        }
    )
    rows = json.loads(download(f"{SERVER}/rows?{query}"))["rows"]
    if len(rows) != limit:
        raise ValueError(
            "Fewer rows than requested. Try a smaller offset or limit."
        )

    manifest = folder / "pairs.csv"
    with manifest.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        pairs = track(rows, "Download LibriRIR pairs")
        for index, item in enumerate(pairs, start=offset):
            row = item["row"]
            if item["row_idx"] != index or row["split"] != "validation":
                raise ValueError(
                    "Unexpected validation row from dataset viewer"
                )

            # Utterance numbers repeat in different chapters.
            source = (
                f"{row['speaker_id']}-{row['chapter_id']}-{row['utterance_id']}"
            )
            pair = {
                "split": "test",
                "source": source,
                "speaker": row["speaker_id"],
                "dataset": f"{DATASET}/validation",
                "sample_id": row["sample_id"],
                "rir_id": row["rir_id"],
            }
            for field, column in (
                ("audio_clean", "clean_file"),
                ("audio_reverb", "convolved_file"),
            ):
                url = row[field][0]["src"]
                if not isinstance(url, str) or not url.startswith(
                    f"{SERVER}/cached-assets/{DATASET}/"
                ):
                    raise ValueError(f"Unexpected audio link for row {index}")
                # Keep filenames local. The viewer links can expire.
                path = folder / f"{index}-{field}.wav"
                path.write_bytes(download(url))
                pair[column] = path.name
            writer.writerow(pair)
    return manifest


def sample_libririr(limit: int, offset: int) -> Path:
    """Cache each range as a local collection with its original row IDs."""

    if not 1 <= limit <= 25 or offset < 0:
        raise ValueError("Choose 1 to 25 pairs and a non-negative offset")

    folder = storage.RAW / "libririr" / f"{offset}-{offset + limit - 1}"
    if not folder.exists():
        with storage.staging(folder) as temp:
            temp.mkdir()
            try:
                write_sample(temp, limit, offset)
            except (KeyError, IndexError, TypeError) as exc:
                raise ValueError(
                    "Unexpected LibriRIR-100 viewer format"
                ) from exc
    return folder / "pairs.csv"
