# Experiment with longer recordings

The app and `analysis predict` use the first four seconds. The following commands reuse the same weights to try two alternatives offline. No retraining is required.

```bash
uv run --no-sync python -m analysis windows long.wav
uv run --no-sync python -m analysis windows --dataset DATASET --output windows.json
```

Use `--checkpoint` to select other weights. Use `--limit 10` with `--dataset` to check the first ten test pairs. The file command prints one JSON object. The dataset command includes the decisions for each test recording and separate error counts for each method.

## What each method sees

We decode a recording once, convert it to 16 kHz mono and cut consecutive four-second windows. For a recording shorter than four seconds, we pad it once as the app does. For longer recordings, we report the unused fraction at the end as `trailing_seconds`. For example, a seven-second recording still gives just one full window.

| Method     | Decision                                                                                          |
| ---------- | ------------------------------------------------------------------------------------------------- |
| `first`    | Score the first window only, even when it is silent. An unusable first window yields no decision. |
| `mean`     | Average all usable spoof scores, then compare the mean with 0.5.                                  |
| `majority` | Each usable score at or above 0.5 votes spoofed. A tie yields no decision.                        |

Scores here are on a 0-1 scale. A `null` in `scores` marks an unusable window, including digital silence. Its position is preserved. No speech activity detector is used, so background noise can still be scored. If no windows are usable, all three decisions are `null`.

With 71 scores of 0.49 and four of 1.0, the majority votes real while the mean is 0.5172. This example illustrates the distinction between the methods.

## How to evaluate it

Use labelled recordings longer than eight seconds from both classes. Include unfamiliar rooms, microphones and speakers where possible. Record false alarms, misses and undecided counts for each method. The counters should sum to twice the number of test pairs for each method. Each decision is counted once per recording. Consecutive windows share the same recording conditions.

Review cases where a method corrects an error and cases where it introduces one. Check partial manipulation separately because averaging can hide a short spoof. The elapsed time includes decoding and scoring all methods after model loading. It does not measure the web request. Keep the existing app behaviour unless representative data supports a change.

For a [clean vs convolved diagnostic](dataset-notes.md), the labels `clean` and `convolved` show the two sides of the same threshold. A `spoof_votes` entry still counts windows at or above 0.5. Keep these results separate from the physical room comparison.
