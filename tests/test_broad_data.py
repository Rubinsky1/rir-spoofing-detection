import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from model.prepare_broad_data import SAMPLE_RATE, build_broad_dataset, noise_bounds, read_metadata


class BroadDatasetTests(unittest.TestCase):
    def test_matched_noise_and_separate_partitions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_dir, noise_dir = root / "input", root / "noise"
            t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
            real = 0.1 * np.sin(2 * np.pi * 440 * t)
            spoof = 0.1 * np.sin(2 * np.pi * 660 * t)
            fields = ["pair_id", "real_file", "spoofed_file", "source", "speaker", "room",
                      "mic", "degrees", "real_duration", "real_rms", "spoofed_rms"]
            for split, speakers in (("train", (1, 2)), ("test", (3,))):
                real_dir, spoof_dir = input_dir / split / "real", input_dir / split / "spoofed"
                real_dir.mkdir(parents=True)
                spoof_dir.mkdir(parents=True)
                with (input_dir / f"{split}_metadata.csv").open("w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=fields)
                    writer.writeheader()
                    for i, speaker in enumerate(speakers):
                        real_name, spoof_name = f"real_{i:05d}.wav", f"spoof_{i:05d}.wav"
                        sf.write(real_dir / real_name, real, SAMPLE_RATE)
                        sf.write(spoof_dir / spoof_name, spoof, SAMPLE_RATE)
                        writer.writerow({"pair_id": i, "real_file": real_name, "spoofed_file": spoof_name,
                                         "source": f"speaker{speaker}", "speaker": speaker, "room": "rm1",
                                         "mic": 1, "degrees": 0, "real_duration": 1, "real_rms": 0.07,
                                         "spoofed_rms": 0.07})
            noise_t = np.arange(SAMPLE_RATE * 30) / SAMPLE_RATE
            for kind in ("babb", "musi", "tele"):
                folder = noise_dir / "rm1" / kind
                folder.mkdir(parents=True)
                sf.write(folder / f"noise-{kind}-mc01-example.wav",
                         0.1 * np.sin(2 * np.pi * 200 * noise_t), SAMPLE_RATE)

            first, second = root / "output", root / "output2"
            build_broad_dataset(input_dir, noise_dir, first)
            build_broad_dataset(input_dir, noise_dir, second)
            for split, count in (("train", 8), ("test", 4)):
                rows = read_metadata(first / f"{split}_metadata.csv")
                self.assertEqual(len(rows), count)
                self.assertEqual(rows, read_metadata(second / f"{split}_metadata.csv"))
                for row in rows:
                    if row["background"] == "none":
                        continue
                    partition = row["noise_partition"]
                    start, end = noise_bounds(SAMPLE_RATE * 30, partition)
                    offset = int(row["noise_start_sample"])
                    self.assertGreaterEqual(offset, start)
                    self.assertLessEqual(offset + SAMPLE_RATE, end)
                    if split == "test":
                        self.assertEqual(partition, "test")
                    mixed_real, _ = sf.read(first / split / "real" / row["real_file"])
                    mixed_spoof, _ = sf.read(first / split / "spoofed" / row["spoofed_file"])
                    original_real, _ = sf.read(input_dir / split / "real" / f"real_{int(row['original_pair_id']):05d}.wav")
                    original_spoof, _ = sf.read(input_dir / split / "spoofed" / f"spoof_{int(row['original_pair_id']):05d}.wav")
                    np.testing.assert_allclose(mixed_real - original_real, mixed_spoof - original_spoof, atol=2 / 32768)
                    self.assertGreater(np.std(mixed_real - original_real), 0.001)
            self.assertEqual({row["noise_partition"] for row in read_metadata(first / "train_metadata.csv") if row["background"] != "none"}, {"train", "validation"})
            with self.assertRaises(FileExistsError):
                build_broad_dataset(input_dir, noise_dir, first)


if __name__ == "__main__":
    unittest.main()
