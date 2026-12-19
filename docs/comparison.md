# Comparing detectors

All detectors take the same 64-band log-mel spectrogram and return one logit per clip. The original `cnn` has 25,633 trainable parameters and looks for local patterns in time and frequency. The alternative `temporal-cnn` has 24,161 and combines all frequency bands at each time step. Its filters slide along time only. Neither design guarantees better predictions on unfamiliar microphones.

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

## Does adversarial training help?

Compare `mlp` with `ac-gan` first. Both average each of the 64 mel bands over four time intervals. The result is a vector of 256 numbers per recording. A small fully connected network (MLP) learns the RIR class from these numbers. It has no convolutional layers and may lose some of the fine timing cues.

These two short runs check that training works. Use a fresh file for each run. For a comparison with the CNNs above, give all four the same epoch budget.

```bash
uv run --no-sync python -m model train --dataset-dir .temp/voices-broad --architecture mlp --seed 42 --epochs 2 --validation-only --output .temp/mlp-42.pth
uv run --no-sync python -m model train --dataset-dir .temp/voices-broad --architecture ac-gan --seed 42 --epochs 2 --validation-only --output .temp/ac-gan-42.pth
uv run --no-sync python -m analysis inspect --checkpoint .temp/ac-gan-42.pth
```

The second run adapts the [auxiliary classifier GAN](https://proceedings.mlr.press/v70/odena17a.html) idea from image synthesis. A generator takes noise and an RIR label and produces a synthetic feature vector. The discriminator learns two questions.

1. Did this vector come from the dataset or the generator? Both physical and convolved training recordings count as dataset examples.
2. Which RIR class does this vector represent? This is the only question used for validation and prediction.

The networks take turns updating. The generator learns to fool the first decision while preserving the requested class. The logged loss is the RIR classification loss on dataset examples. The generated vectors are training aids. They do not produce WAV files or measured room responses.

`mlp` has 24,497 parameters. The discriminator adds 49, and its generator has 23,456 more during training. Compare their validation scores on the same speakers, including the short and leading-silence conditions. With a tiny run, inspect whether either model predicts one class for every example. A better result on one seed alone is weak evidence.

Only the discriminator is saved. `--init-weights` starts a new generator and optimizers. The app can load an `ac-gan` checkpoint using the same `RIR_CHECKPOINT` setting as the CNN. It still expects a recording as input.

## Evaluate the selected model

Once you have chosen the model, replace `selected.pth` below with its actual path. Save the commit, seed, dataset preparation commands and log alongside the results.

```bash
uv run --no-sync python -m analysis evaluate .temp/voices-broad --checkpoint selected.pth --mode standard --csv .temp/standard.csv
uv run --no-sync python -m analysis evaluate .temp/voices-broad --checkpoint selected.pth --mode short --csv .temp/short.csv
uv run --no-sync python -m analysis evaluate .temp/voices-broad --checkpoint selected.pth --mode leading_silence --csv .temp/leading.csv
```

Report false alarms among real clips and misses among spoofed clips separately. Count the number of source utterances too. Several augmented pairs may come from one source. A held-out speaker can still be recorded with a familiar microphone in a familiar room.

To try the selected file in the app, set `RIR_CHECKPOINT` in the root `.env` and restart the backend. Leave the original checkpoint in place as a reference.
