"""Install the public VOiCES devkit or just the impulse used in the demo."""

import gzip
import hashlib
import shutil
import tarfile
from pathlib import Path
from urllib.request import Request, urlopen

from model import storage
from model.progress import byte_progress

URL = (
    "https://lab41openaudiocorpus.s3.us-east-1.amazonaws.com/"
    "VOiCES_devkit.tar.gz"
)
# Resume only against the same S3 object. A multipart ETag is a version marker.
ETAG = '"6b7099813f051cc9555a1ff30d304186-3522"'
SIZE = 29_543_349_376
GIB = 1024**3
RIR = "Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo.wav"
RIR_SHA256 = "391cb0a087b41e4a798f38f2df4be6fcbd7acaa7c45ace7c6ad12003226725bb"


def check_devkit(root: Path) -> None:
    """Catch the common extra VOiCES_devkit folder after manual extraction."""

    required = (
        "references/train_index.csv",
        "references/test_index.csv",
        "source-16k",
        "distant-16k/room-response",
    )
    for item in required:
        if not (root / item).exists():
            raise ValueError(
                f"Missing {item} under {root}. Link the folder containing "
                "references, source-16k and distant-16k. An existing folder "
                "will be left alone."
            )


def download_archive(path: Path) -> None:
    """Keep the partial download across interruptions, including Ctrl+C."""

    if path.is_symlink():
        raise ValueError(f"Refusing to append to a link: {path}")
    offset = path.stat().st_size if path.exists() else 0
    if offset > SIZE:
        raise ValueError(f"Unexpected size for {path}")
    # Budget for the archive and extracted audio on the raw data drive.
    if shutil.disk_usage(path.parent).free < SIZE - offset + 40 * GIB:
        raise ValueError(
            "Allow 68 GiB free for a new devkit download and extraction"
        )
    if offset == SIZE:
        return

    headers = {"If-Match": ETAG, "Range": f"bytes={offset}-"}
    with (
        byte_progress("Download VOiCES", SIZE, offset) as report,
        urlopen(Request(URL, headers=headers), timeout=120) as response,
    ):
        expected = f"bytes {offset}-{SIZE - 1}/{SIZE}"
        if (
            response.status != 206
            or response.headers.get("Content-Range") != expected
        ):
            raise OSError("Unexpected download range. Partial file unchanged.")
        with path.open("ab") as file:
            while chunk := response.read(4 * 1024**2):
                file.write(chunk)
                offset = file.tell()
                report(offset)
    if offset != SIZE:
        raise OSError("Download interrupted. Run the same command to resume.")


def extract_archive(archive: Path, folder: Path) -> None:
    """
    Unpack only regular files in the expected tree. Never follow tar links.
    """

    folder.mkdir()
    size = archive.stat().st_size
    with (
        archive.open("rb") as raw,
        gzip.GzipFile(fileobj=raw) as stream,
        byte_progress("Extract VOiCES", size) as report,
    ):
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for entry in tar:
                relative = Path(entry.name).relative_to("VOiCES_devkit")
                if ".." in relative.parts or not (
                    entry.isdir() or entry.isfile()
                ):
                    raise ValueError(f"Unexpected archive entry: {entry.name}")
                entry.name = relative.as_posix()
                tar.extract(entry, path=folder, filter="data")
                # Only the compressed size is known before extraction.
                position = raw.tell()
                if position < size:
                    report(position)
        # Reading to the end also checks the gzip trailer.
        while stream.read(1024**2):
            pass
        check_devkit(folder)
        report(size)


def ensure_voices(download: bool) -> Path:
    """A complete local copy or directory link always wins over the network."""

    root = storage.VOICES
    if root.exists() or root.is_symlink():
        check_devkit(root)
    elif not download:
        raise ValueError(
            "Link data/raw/voices or add --download for the 27.5 GiB devkit"
        )
    else:
        archive = root.parent / ".voices.tar.gz.part"
        with storage.staging(root) as folder:
            download_archive(archive)
            extract_archive(archive, folder)
        archive.unlink()
    return root


def fetch_rir() -> None:
    """Read the first part of the archive for the room 1, mic 1 demo."""

    target = storage.DEMO_RIR
    if target.is_file() or storage.VOICES.is_dir():
        from model.voices.recordings import demo_response

        demo_response()
        print("Demo response already available")
        return

    # This file occurs near the start. Never fetch the rest for the app.
    request = Request(
        URL, headers={"Range": "bytes=0-16777215", "If-Match": ETAG}
    )
    with urlopen(request, timeout=60) as response:
        if response.status != 206:
            raise OSError("The server did not honour the requested byte range")
        with tarfile.open(fileobj=response, mode="r|gz") as tar:
            for entry in tar:
                if entry.isfile() and Path(entry.name).name == RIR:
                    source = tar.extractfile(entry)
                    if source is None:
                        break
                    samples = source.read(1024**2)
                    if hashlib.sha256(samples).hexdigest() != RIR_SHA256:
                        raise ValueError("Unexpected demo impulse")
                    with storage.staging(target) as file:
                        file.write_bytes(samples)
                    print(f"Saved {target}")
                    return
    raise ValueError("Demo impulse absent from the archive prefix")
