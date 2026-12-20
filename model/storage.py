"""One directory for the raw recordings, derived data and experiment results."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
VOICES = RAW / "voices"
DEMO_RIR = RAW / "demo-rir.wav"
DATASETS = DATA / "datasets"
CHECKPOINTS = DATA / "checkpoints"
REPORTS = DATA / "reports"


def name(value: str) -> str:
    """A name selects one entry. Link the entry to use another drive."""

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value):
        raise ValueError(
            f"Use a name like 'run-1', without a path or extension: {value!r}"
        )
    return value


def checkpoint(key: str = "demo") -> Path:
    """Training, the web app and offline analysis use the same weights."""

    return CHECKPOINTS / f"{name(key)}.pth"


def report(key: str, extension: str) -> Path:
    """Check a new report name before spending time scoring recordings."""

    return new_output(REPORTS / f"{name(key)}.{extension}")


def local_file(root: Path, value: str) -> Path:
    """
    Resolve source filenames inside a collection, including linked folders.
    """

    relative = Path(value)
    if relative.anchor or ".." in relative.parts:
        raise ValueError(f"Expected a relative filename in {root}: {value}")
    return root / relative


def dataset(key: str) -> Path:
    """Accept prepared sets, including links to a previous experiment."""

    path = DATASETS / name(key)
    if not (path / "test_metadata.csv").is_file():
        raise ValueError(
            f"No prepared dataset at {path}. Run prepare or check the link."
        )
    return path


def new_output(path: Path) -> Path:
    """Protect previous runs, including broken links."""

    if path.exists() or path.is_symlink():
        raise FileExistsError(f"{path} already exists. Choose a new name.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# FIXME: Check deprecation warning
@contextmanager
def staging(target: Path) -> Iterator[Path]:
    """Publish a file or directory only when the entire write succeeds."""

    new_output(target)
    with TemporaryDirectory(dir=target.parent, prefix=".building-") as temp:
        staged = Path(temp) / target.name
        yield staged
        staged.rename(new_output(target))


def inventory() -> None:
    """List local names without walking through thousands of WAVs."""

    for folder in (RAW, DATASETS, CHECKPOINTS, REPORTS):
        entries = []
        for path in sorted(folder.glob("*")):
            if path.name == ".voices.tar.gz.part":
                entries.append(
                    f"VOiCES download"
                    f" ({path.stat().st_size / 1024**3:.1f} GiB cached)"
                )
            if path.name.startswith("."):
                continue
            label = path.stem if folder == CHECKPOINTS else path.name
            entries.append(label if path.exists() else f"{label} (broken link)")
        print(f"data/{folder.name}: {', '.join(entries) or '-'}")
