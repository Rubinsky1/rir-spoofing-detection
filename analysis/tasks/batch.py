"""Write one JSON result per file, using a single model for the whole run."""

import json
import sys
from collections.abc import Iterable
from pathlib import Path

from torch import nn

from analysis.tasks.predict import predict_file
from model.errors import InvalidAudioError
from model.inference import Scorer


def score_request(scorer: Scorer, path: Path) -> dict[str, object]:
    """Report a bad recording without losing the next file in the queue."""

    try:
        return dict(predict_file(scorer, path))
    except InvalidAudioError as exc:
        return {"filename": path.name, "error": str(exc), "code": 2}
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Prediction failed: {exc}", file=sys.stderr)
        return {"filename": path.name, "error": "Prediction failed", "code": 1}


def stdin_paths() -> Iterable[Path]:
    """Read JSON strings so spaces and line breaks in names stay unambiguous."""

    for line in sys.stdin:
        path = json.loads(line)
        if not isinstance(path, str) or not path:
            raise ValueError("Expected one JSON path string per line")
        yield Path(path)


def score_files(model: nn.Module, paths: Iterable[Path]) -> int:
    """Flush each line immediately so the app can wait for a single reply."""

    scorer = Scorer(model)
    status = 0
    for path in paths:
        result = score_request(scorer, path)
        print(json.dumps(result, allow_nan=False), flush=True)
        if "error" in result:
            status = 1
    return status
