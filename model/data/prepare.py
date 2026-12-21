"""Convert each source to matching WAVs, then publish the finished set."""

import json
from pathlib import Path

from model import storage
from model.data.libririr import sample_libririr
from model.data.manifest import import_pairs
from model.data.splits import load_splits
from model.voices.augment import build_broad_dataset
from model.voices.download import ensure_voices
from model.voices.prepare import prepare_dataset


def finish(folder: Path, **settings: object) -> None:
    """Keep enough information to tell a short pilot from a full run."""

    load_splits(folder)
    (folder / "preparation.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )


def prepare(
    source: str,
    name: str | None,
    limit: int | None,
    offset: int,
    seed: int,
    download: bool,
) -> None:
    """Built-in sources and local pairs all produce the same layout."""

    storage.name(source)
    target = storage.DATASETS / storage.name(name or source)
    if source == "voices" and limit == 1:
        raise ValueError(
            "Preparing training pairs needs at least two speakers. "
            "Try --limit 20."
        )
    if source != "voices" and download:
        raise ValueError("--download is only needed for VOiCES")
    if source != "libririr" and offset:
        raise ValueError("--offset is only available for LibriRIR")
    with storage.staging(target) as folder:
        if source == "voices":
            prepare_dataset(ensure_voices(download), folder, limit, seed)
            finish(folder, source=source, limit=limit, seed=seed)
        elif source == "libririr":
            count = limit or 10
            import_pairs(sample_libririr(count, offset), folder)
            finish(folder, source=source, limit=count, offset=offset)
        else:
            if limit:
                raise ValueError("Select pairs in your pairs.csv file")
            manifest = storage.RAW / source / "pairs.csv"
            if not manifest.is_file():
                raise ValueError(f"Expected {manifest} for this collection")
            import_pairs(manifest, folder)
            finish(folder, source=source)
    print(f"Prepared {target}")


def augment(source: str, name: str | None, seed: int) -> None:
    """Add matched distractors only to a physical VOiCES dataset."""

    base = storage.dataset(source)
    target = storage.DATASETS / storage.name(name or f"{source}-noise")
    with storage.staging(target) as folder:
        build_broad_dataset(base, ensure_voices(False), folder, seed)
        finish(folder, source=source, augmentation="voices", seed=seed)
    print(f"Prepared {target}")
