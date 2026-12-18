"""Forward the current Node backend call to python -m analysis apply-rir."""

import sys

from analysis.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["apply-rir", *sys.argv[1:]]))
