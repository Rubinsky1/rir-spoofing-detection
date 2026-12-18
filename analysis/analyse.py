"""Forward the current Node backend call to python -m analysis predict."""

import sys

from analysis.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["predict", *sys.argv[1:]]))
