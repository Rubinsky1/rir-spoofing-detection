# Comparing detectors

Both detectors take the same 64-band log-mel spectrogram and return one logit per clip. The original `cnn` has 25,633 trainable parameters and looks for local patterns in time and frequency. The alternative `temporal-cnn` has 24,161 and combines all frequency bands at each time step. Its filters slide along time only. Neither design guarantees better predictions on unfamiliar microphones.

## Select on validation speakers

Start from one prepared dataset. Use fresh output filenames for each run. Keep the same data, training budget and seed for both architectures.

```bash
uv run --no-sync python -m model audit .temp/voices-broad
uv run --no-sync python -m model train --dataset-dir .temp/voices-broad --architecture cnn --seed 42 --epochs 15 --validation-only --output .temp/cnn-42.pth
uv run --no-sync python -m model train --dataset-dir .temp/voices-broad --architecture temporal-cnn --seed 42 --epochs 15 --validation-only --output .temp/temporal-42.pth
uv run --no-sync python -m analysis inspect --checkpoint .temp/cnn-42.pth
uv run --no-sync python -m analysis inspect --checkpoint .temp/temporal-42.pth
```

The seed controls initialization and the shuffled file order. The speaker split remains fixed so the background noise partitions stay aligned. GPU kernels and random augmentation can still vary. Compare the best validation balanced accuracy, averaged equally over two classes and three conditions. Record the epoch and per-class validation results. If time permits, repeat with more seeds.

## Evaluate the selected model

Once you have chosen the model, replace `selected.pth` below with its actual path. Save the commit, seed, dataset preparation commands and log alongside the results.

```bash
uv run --no-sync python -m analysis evaluate .temp/voices-broad --checkpoint selected.pth --mode standard --csv .temp/standard.csv
uv run --no-sync python -m analysis evaluate .temp/voices-broad --checkpoint selected.pth --mode short --csv .temp/short.csv
uv run --no-sync python -m analysis evaluate .temp/voices-broad --checkpoint selected.pth --mode leading_silence --csv .temp/leading.csv
```

Report false alarms among real clips and misses among spoofed clips separately. Count the number of source utterances too. Several augmented pairs may come from one source. A held-out speaker can still be recorded with a familiar microphone in a familiar room.

To try the selected file in the app, set `RIR_CHECKPOINT` in the root `.env` and restart the backend. Leave the original checkpoint in place as a reference.
