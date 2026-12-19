"""Summarise the recording groups used for a detector experiment."""

from collections.abc import Mapping
from pathlib import Path

from model.data.dataset import (
    RIRSpoofDataset,
    speaker_split_indices,
    validate_test_split,
)
from model.data.layout import DatasetSplit, PairRow
from model.data.splits import validation_speakers

COLUMNS = ("pair_id", "speaker", "source", "room", "mic")


def groups(rows: list[PairRow]) -> dict[str, set[tuple[str, ...]]]:
    """A microphone number can mean a different position in another room."""

    return {
        "speakers": {(row["speaker"],) for row in rows},
        "sources": {(row["source"],) for row in rows},
        "rooms": {(row["room"],) for row in rows if row.get("room")},
        "room_mic_pairs": {
            (row["room"], row["mic"])
            for row in rows
            if row.get("room") and row.get("mic")
        },
    }


def audit_dataset(root: Path) -> Mapping[str, object]:
    """Run the training split checks and count the groups behind the WAVs."""

    train = DatasetSplit(root, "train")
    test = DatasetSplit(root, "test")
    if not train.metadata.exists():
        test_rows = test.read_pairs(
            "pair_id", "speaker", "source", "comparison"
        )
        # External pairs make no claim about the detector's training data.
        validate_test_split([], test)
        summary = {key: len(ids) for key, ids in groups(test_rows).items()}
        summary["pairs"] = len(test_rows)
        summary["known_rirs"] = len(
            {row["rir_id"] for row in test_rows if row.get("rir_id")}
        )
        summary["missing_room_or_mic"] = sum(
            not row.get("room") or not row.get("mic") for row in test_rows
        )
        return {
            "test_only": True,
            "comparison": test_rows[0]["comparison"],
            "test": summary,
        }

    rows = train.read_pairs(*COLUMNS)
    test_rows = test.read_pairs(*COLUMNS)

    # Reuse the checks for filenames, speaker overlap and noise partitions.
    speaker_split_indices(RIRSpoofDataset(train), rows)
    validate_test_split(rows, test)

    held_out = validation_speakers(row["speaker"] for row in rows)
    splits = {
        "train": [row for row in rows if row["speaker"] not in held_out],
        "validation": [row for row in rows if row["speaker"] in held_out],
        "test": test_rows,
    }
    report: dict[str, dict[str, int]] = {}
    counts = {name: groups(pairs) for name, pairs in splits.items()}
    for name, pairs in splits.items():
        report[name] = {"pairs": len(pairs)}
        for field, values in counts[name].items():
            report[name][field] = len(values)

    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        report[f"{left}_{right}_overlap"] = {
            field: len(values & counts[right][field])
            for field, values in counts[left].items()
        }
    return report
