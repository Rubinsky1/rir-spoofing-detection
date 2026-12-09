import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from analysis.analyse import analyse
from model.train_detector import RIRSpoofDetector


class AnalysisTests(unittest.TestCase):
    def test_analysis_uses_model_score_for_both_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "sample.wav"
            weights_path = Path(directory) / "weights.pth"
            samples = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000).astype(np.float32)
            sf.write(audio_path, samples, 16000)
            for bias, expected in ((2.0, True), (-2.0, False)):
                model = RIRSpoofDetector()
                for parameter in model.parameters():
                    torch.nn.init.zeros_(parameter)
                torch.nn.init.constant_(model.classifier[-1].bias, bias)
                torch.save(model.state_dict(), weights_path)
                with patch.dict(os.environ, {"RIR_MODEL_PATH": str(weights_path)}):
                    result = analyse(audio_path)
                self.assertEqual(result["manipulated"], expected)
                self.assertAlmostEqual(result["score"], 88.1 if expected else 11.9)
                self.assertEqual(result["filename"], "sample.wav")
                self.assertEqual(result["sizeBytes"], audio_path.stat().st_size)

    def test_missing_weights_reports_error(self):
        with tempfile.TemporaryDirectory() as directory:
            weights_path = Path(directory) / "missing.pth"
            with patch.dict(os.environ, {"RIR_MODEL_PATH": str(weights_path)}):
                with self.assertRaisesRegex(FileNotFoundError, "Model weights not found"):
                    analyse("unused.wav")

    def test_broad_checkpoint_is_default_and_env_can_override_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio_path = root / "sample.wav"
            samples = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000).astype(np.float32)
            sf.write(audio_path, samples, 16000)
            broad_path = root / "rir_spoof_detector_broad.pth"
            legacy_path = root / "rir_spoof_detector.pth"
            for path, bias in ((broad_path, 2.0), (legacy_path, -2.0)):
                model = RIRSpoofDetector()
                for parameter in model.parameters():
                    torch.nn.init.zeros_(parameter)
                torch.nn.init.constant_(model.classifier[-1].bias, bias)
                torch.save(model.state_dict(), path)
            with patch("analysis.analyse.ROOT_DIR", root):
                with patch.dict(os.environ, {"RIR_MODEL_PATH": ""}):
                    self.assertTrue(analyse(audio_path)["manipulated"])
                with patch.dict(os.environ, {"RIR_MODEL_PATH": str(legacy_path)}):
                    self.assertFalse(analyse(audio_path)["manipulated"])
                broad_path.unlink()
                with patch.dict(os.environ, {"RIR_MODEL_PATH": ""}):
                    self.assertFalse(analyse(audio_path)["manipulated"])

    def test_empty_audio_reports_error(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "empty.wav"
            weights_path = Path(directory) / "weights.pth"
            sf.write(audio_path, np.array([], dtype=np.float32), 16000)
            torch.save(RIRSpoofDetector().state_dict(), weights_path)
            with patch.dict(os.environ, {"RIR_MODEL_PATH": str(weights_path)}):
                with self.assertRaisesRegex(ValueError, "Audio file is empty"):
                    analyse(audio_path)

    def test_silence_reports_error(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "silent.wav"
            weights_path = Path(directory) / "weights.pth"
            sf.write(audio_path, np.zeros(16000, dtype=np.float32), 16000)
            torch.save(RIRSpoofDetector().state_dict(), weights_path)
            with patch.dict(os.environ, {"RIR_MODEL_PATH": str(weights_path)}):
                with self.assertRaisesRegex(ValueError, "contains only silence"):
                    analyse(audio_path)

    def test_silent_analysis_window_reports_error(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "silent_start.wav"
            weights_path = Path(directory) / "weights.pth"
            sf.write(audio_path, np.concatenate([np.zeros(64000), np.ones(16000) * 0.1]), 16000)
            torch.save(RIRSpoofDetector().state_dict(), weights_path)
            with patch.dict(os.environ, {"RIR_MODEL_PATH": str(weights_path)}):
                with self.assertRaisesRegex(ValueError, "first 4 seconds contain only silence"):
                    analyse(audio_path)


if __name__ == "__main__":
    unittest.main()
