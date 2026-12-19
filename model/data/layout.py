"""The files shared by dataset preparation, training and evaluation."""

import csv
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

    def read_pairs(self, *extra_columns: str) -> list[PairRow]:
        """Read matched filenames and any fields needed by the caller."""

        required = {"real_file", "spoofed_file", *extra_columns}
        with self.metadata.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"{self.metadata} missing columns: {sorted(missing)}"
                )
            rows = list(reader)

        if not rows:
            raise ValueError(f"No matched pairs in {self.metadata}")

        comparisons = {row.get("comparison", PHYSICAL) for row in rows}
        if len(comparisons) != 1 or not comparisons <= {PHYSICAL, CLEAN}:
            raise ValueError(f"Unknown or mixed comparisons in {self.metadata}")

        seen: set[str] = set()
        for line, row in enumerate(rows, start=2):
            if any(not (row[key] or "").strip() for key in required):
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

            if "pair_id" in row:
                key = (row["pair_id"] or "").strip()
                if not key or key in seen:
                    raise ValueError(
                        f"Missing or duplicate pair_id at line {line}"
                    )
                seen.add(key)

        return rows
