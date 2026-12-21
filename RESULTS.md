# VOiCES evaluation

The temporal CNN classified **11,587 of 12,800 recordings correctly (90.52%)** using the first four seconds. Averaging its scores across the recording raised this to **11,923 (93.15%)** in an exploratory offline comparison. The browser uses the first four seconds with the `demo` CNN by default.

## What we measured

Each pair contains a physical room recording and the same source speech convolved with a measured room impulse response. We matched duration and level. Each pair appears without added noise and with three shared backgrounds (babble, music and television).

| Split      | Speakers | Source utterances |  Pairs |
| ---------- | -------: | ----------------: | -----: |
| Training   |      160 |               320 | 10,240 |
| Validation |       40 |                80 |  2,560 |
| Test       |      100 |               200 |  6,400 |

The splits have separate speakers and sources. All share four rooms and eight room&mdash;microphone combinations. Multiple recordings come from each source. These results measure performance on new speakers in familiar acoustic settings.

## First four seconds

We trained each architecture for 15 epochs with seed 42. We kept the epoch with the highest validation accuracy averaged equally over both classes and all three conditions. Each test column uses the same 6,400 pairs at a fixed spoof threshold of 0.5. Short clips use up to 2.3 seconds followed by zero padding. The silence condition adds one second of silence at the start.

| Checkpoint        | Epoch | Validation | Standard |  Short | Leading silence | Test mean |
| ----------------- | ----: | ---------: | -------: | -----: | --------------: | --------: |
| `temporal-cnn-42` |     7 |     87.95% |   90.52% | 82.95% |          86.01% |    86.49% |
| `cnn-42`          |    15 |     83.84% |   78.31% | 86.51% |          89.13% |    84.65% |
| `mlp-42`          |    14 |     79.61% |   85.23% | 70.43% |          82.69% |    79.45% |
| `ac-gan-42`       |     9 |     74.93% |   73.41% | 72.98% |          74.59% |    73.66% |

We calculated the test mean from unrounded accuracies. Among these four architectures, the temporal CNN led on standard recordings. The CNN led on short clips and clips with leading silence.

Two additional checkpoints provide context on the same test set.

| Checkpoint    | Standard |  Short | Leading silence | Test mean |
| ------------- | -------: | -----: | --------------: | --------: |
| `cnn-base-42` |   76.85% | 64.66% |          66.74% |    69.42% |
| `demo`        |   90.45% | 82.18% |          86.71% |    86.45% |

- `cnn-base-42` trained and validated without the three extra backgrounds. The augmented run also had four times as many updates per epoch, so the comparison cannot isolate the effect of noise alone.
- `demo` predates the recorded training runs. Its weights lack split metadata, so we cannot confirm independence from the test set.

## Longer recordings

We compared consecutive four-second windows on the standard test audio. The mean uses unrounded spoof scores, with one decision per recording. A short recording gets one padded window. Longer recordings drop any incomplete final window.

| Model        | First window | Mean score | Majority vote | Tied votes |
| ------------ | -----------: | ---------: | ------------: | ---------: |
| Temporal CNN |       90.52% |     93.15% |        91.54% |        269 |
| CNN          |       78.31% |     77.64% |        75.61% |        546 |

All percentages use 12,800 recordings as the denominator. Ties give no decision and count towards the denominator only. Averaging reduced temporal CNN false alarms from 539 to 385 and missed spoofs from 674 to 492. It hurt the CNN slightly. We first explored windowing on a subset of this test set, so the full comparison needs independent confirmation.

## Repeat the evaluation

For tables only, run `uv run --no-sync rir.py report` after [setup](README.md). This reads our saved summary.

To score the audio again with the six included checkpoints, use Bash or Git Bash. Preparing VOiCES downloads 27.5 GiB unless the devkit is already present. Skip the first two commands if you already have `full-noise`.

```sh
uv run --no-sync rir.py prepare voices --download --name full --seed 42
uv run --no-sync rir.py augment full --seed 42
```

Run the following once with fresh output names. The pilot and the 200-pair window comparison cannot supply the full results.

```bash
(
  set -e

  uv run --no-sync rir.py audit full-noise --save full-noise-audit

  for run in temporal-cnn-42 cnn-42 mlp-42 ac-gan-42 cnn-base-42 demo; do
    uv run --no-sync rir.py inspect -c "$run" --save "$run-info"
    uv run --no-sync rir.py evaluate full-noise -c "$run" --mode all --save "$run"
  done

  for run in temporal-cnn-42 cnn-42; do
    uv run --no-sync rir.py windows --dataset full-noise -c "$run" --save "$run-windows-full"
  done

  uv run --no-sync rir.py report data --out data/report-local
)
```

Open `data/report-local/RESULTS.md`. The last command reads the exports in `data/reports/` and the weights in `data/checkpoints/`. You can repeat just this command to regenerate the tables and figures.

To train a new model alongside the saved weights, run the following command. The original run used a GeForce RTX 4060 with the `cu132` environment. Results may vary across runs.

```sh
uv run --no-sync rir.py train full-noise temporal-repeat --arch temporal-cnn --epochs 15 --seed 42
```
