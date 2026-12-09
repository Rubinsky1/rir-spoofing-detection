import json
import math
import os
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))


def analyse(path):
    import torch
    from model.train_detector import RIRSpoofDataset, RIRSpoofDetector

    configured_model = os.environ.get("RIR_MODEL_PATH")
    if configured_model:
        weights_path = Path(configured_model).expanduser()
    else:
        weights_path = ROOT_DIR / "rir_spoof_detector_broad.pth"
        if not weights_path.is_file():
            weights_path = ROOT_DIR / "rir_spoof_detector.pth"
        if not weights_path.is_file():
            weights_path = ROOT_DIR / "rir_spoof_detector.pth.zip"
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Model weights not found: {weights_path}. Train the model or set RIR_MODEL_PATH."
        )

    model = RIRSpoofDetector()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()
    spec = RIRSpoofDataset(".", ".")._load_and_preprocess(path).unsqueeze(0)
    with torch.no_grad():
        probability = torch.sigmoid(model(spec)).item()
    if not math.isfinite(probability):
        raise ValueError("The model produced a non-finite score for this audio file.")
    return {
        "filename": os.path.basename(path),
        "sizeBytes": os.path.getsize(path),
        "manipulated": probability >= 0.5,
        "score": round(probability * 100, 1),
    }


def main():
    if len(sys.argv) != 2:
        print(json.dumps({"error": "Usage: analyse.py <audio_file>"}))
        return 2
    try:
        print(json.dumps(analyse(sys.argv[1])))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
