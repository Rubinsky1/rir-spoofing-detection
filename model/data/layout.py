"""The files shared by dataset preparation, training and evaluation."""

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

# CSV values start out as strings, including numeric fields such as mic.
PairRow = dict[str, str]
PHYSICAL = "physical-vs-convolved"
CLEAN = "clean-vs-convolved"


@dataclass(frozen=True)
class DatasetSplit:
    """Locate one split of a prepared dataset without opening any files."""

    root: Path
    name: str

    @property
    def real(self) -> Path:
        """Reference WAVs, normally physical room recordings."""

        return self.root / self.name / "real"

    @property
    def spoofed(self) -> Path:
        """Directory of recordings with a digitally added room response."""

        return self.root / self.name / "spoofed"

    @property
    def metadata(self) -> Path:
        """CSV that links each real recording to its spoofed partner."""

        return self.root / f"{self.name}_metadata.csv"

    def create(self) -> None:
        """Create empty directories so we never mix two preparation runs."""

        self.real.mkdir(parents=True)
        self.spoofed.mkdir(parents=True)

    def output_pair(self, index: int) -> tuple[Path, Path]:
        """Assign the same numeric suffix to both recordings."""

        return (
            self.real / f"real_{index:05d}.wav",
            self.spoofed / f"spoof_{index:05d}.wav",
        )

    def write_pairs(self, rows: Sequence[Mapping[str, object]]) -> None:
        """Use the same metadata format for each preparation method."""

        with self.metadata.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"{self.name}: {len(rows)} pairs", flush=True)

    def read_pairs(self, *extra_columns: str) -> list[PairRow]:
        """Read matched filenames and any fields needed by the caller."""

        required = {
            "pair_id",
            "source",
            "speaker",
            "real_file",
            "spoofed_file",
            *extra_columns,
        }
        with self.metadata.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"{self.metadata} missing columns: {sorted(missing)}"
                )
            if len(set(reader.fieldnames or [])) != len(
                reader.fieldnames or []
            ):
                raise ValueError(f"Duplicate columns in {self.metadata}")
            rows = list(reader)

        if not rows:
            raise ValueError(f"No matched pairs in {self.metadata}")

        comparisons = {row.get("comparison", PHYSICAL) for row in rows}
        if len(comparisons) != 1 or not comparisons <= {PHYSICAL, CLEAN}:
            raise ValueError(f"Unknown or mixed comparisons in {self.metadata}")

        self.check_rows(rows, required)
        self.check_files(rows)
        return rows

    def check_rows(self, rows: list[PairRow], required: set[str]) -> None:
        """Pair IDs must be unique and filenames must stay in the split."""

        seen: set[str] = set()
        for line, row in enumerate(rows, start=2):
            if None in row or any(
                not (row[key] or "").strip() for key in required
            ):
                raise ValueError(
                    f"Incomplete pair in {self.metadata} at line {line}"
                )

            # Prepared metadata stores filenames within a class directory.
            for field in ("real_file", "spoofed_file"):
                name = row[field]
                if not name.endswith(".wav") or any(c in name for c in "/\\:"):
                    raise ValueError(
                        f"Invalid WAV name in {field} at line {line}"
                    )

            key = row["pair_id"].strip()
            if key in seen:
                raise ValueError(f"Duplicate pair_id at line {line}")
            seen.add(key)

    def check_files(self, rows: list[PairRow]) -> None:
        """Each class must contain exactly the WAV files listed in the CSV."""

        for folder, column in (
            (self.real, "real_file"),
            (self.spoofed, "spoofed_file"),
        ):
            listed = [row[column] for row in rows]
            actual = {
                p.name
                for p in folder.glob("*.wav")
                if not p.name.startswith(".") and p.is_file()
            }
            if len(listed) != len(actual) or set(listed) != actual:
                raise ValueError(
                    f"WAVs in {folder} do not match {self.metadata}"
                )
