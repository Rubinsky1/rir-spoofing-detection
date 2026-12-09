import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf
import torch

from model.train_detector import NUM_SAMPLES, SAMPLE_RATE, RIRSpoofDataset, speaker_split_indices


class TrainingDataTests(unittest.TestCase):
    def test_short_and_leading_silence_apply_to_both_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real, spoof = root / "real", root / "spoofed"
            real.mkdir()
            spoof.mkdir()
            audio = np.full(SAMPLE_RATE * 4, 0.25, dtype=np.float32)
            sf.write(real / "real.wav", audio, SAMPLE_RATE)
            sf.write(spoof / "spoof.wav", audio, SAMPLE_RATE)

            for mode in ("short", "leading_silence"):
                dataset = RIRSpoofDataset(real, spoof, mode=mode)
                waveforms = []
                dataset.mel_spectrogram = lambda waveform: waveforms.append(waveform.clone()) or waveform
                dataset.amplitude_to_db = lambda waveform: waveform
                for index in range(len(dataset)):
                    dataset[index]
                self.assertTrue(torch.equal(waveforms[0], waveforms[1]))
                self.assertEqual(waveforms[0].shape[1], NUM_SAMPLES)
                if mode == "short":
                    self.assertTrue(torch.all(waveforms[0][:, int(2.3 * SAMPLE_RATE):] == 0))
                else:
                    self.assertTrue(torch.all(waveforms[0][:, :SAMPLE_RATE] == 0))
                    self.assertGreater(waveforms[0][0, SAMPLE_RATE].item(), 0)

    def test_speaker_split_keeps_pairs_and_speakers_together(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real, spoof = root / "real", root / "spoofed"
            real.mkdir()
            spoof.mkdir()
            metadata = root / "train_metadata.csv"
            with metadata.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=["speaker", "real_file", "spoofed_file"])
                writer.writeheader()
                for i in range(10):
                    real_name, spoof_name = f"real_{i}.wav", f"spoof_{i}.wav"
                    (real / real_name).touch()
                    (spoof / spoof_name).touch()
                    writer.writerow({"speaker": str(i // 2), "real_file": real_name, "spoofed_file": spoof_name})
            dataset = RIRSpoofDataset(real, spoof)
            train, val = speaker_split_indices(dataset, metadata)
            self.assertEqual((train, val), speaker_split_indices(dataset, metadata))
            train_names = {Path(dataset.files[i]).name for i in train}
            val_names = {Path(dataset.files[i]).name for i in val}
            for i in range(10):
                group = train_names if f"real_{i}.wav" in train_names else val_names
                self.assertIn(f"spoof_{i}.wav", group)
                self.assertIn(f"real_{i ^ 1}.wav", group)

            (real / "real_0.wav").unlink()
            with self.assertRaisesRegex(ValueError, "do not match"):
                speaker_split_indices(RIRSpoofDataset(real, spoof), metadata)

    def test_augmentation_is_not_conditioned_on_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real, spoof = root / "real", root / "spoofed"
            real.mkdir()
            spoof.mkdir()
            audio = np.linspace(-0.5, 0.5, SAMPLE_RATE * 6, dtype=np.float32)
            sf.write(real / "real.wav", audio, SAMPLE_RATE)
            sf.write(spoof / "spoof.wav", audio, SAMPLE_RATE)
            dataset = RIRSpoofDataset(real, spoof, mode="augment")
            for seed in range(10):
                torch.manual_seed(seed)
                real_spec, real_label = dataset[0]
                torch.manual_seed(seed)
                spoof_spec, spoof_label = dataset[1]
                self.assertEqual(real_label.item(), 0)
                self.assertEqual(spoof_label.item(), 1)
                self.assertTrue(torch.equal(real_spec, spoof_spec))


if __name__ == "__main__":
    unittest.main()
