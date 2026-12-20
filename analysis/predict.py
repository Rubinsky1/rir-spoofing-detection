"""One JSON record per input file, in order."""

import json
from pathlib import Path

from model.errors import InvalidAudioError
from model.inference import Scorer


def predict_files(scorer: Scorer, files: tuple[Path, ...]) -> int:
    """Continue after bad recordings and report failure to shell scripts."""

    status = 0
    for path in files:
        try:
            result = scorer.predict(path, path.name, path.stat().st_size)
        except (InvalidAudioError, OSError, RuntimeError) as exc:
            result = {"filename": path.name, "error": str(exc)}
            status = 1
        print(json.dumps(result, allow_nan=False), flush=True)
    return status
