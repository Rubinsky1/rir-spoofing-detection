# RIR Spoofing Detection

Audio Processing & Indexing final project. We use a CNN to detect whether room acoustics were digitally added to a speech recording.

## Run the application

Install [Node.js](https://nodejs.org/) 24 LTS (or compatible 22/26 LTS), npm and [uv](https://docs.astral.sh/uv/getting-started/installation/).

Run these commands from the repository root.

```bash
uv sync --locked --extra cpu
npm ci
npm run dev:backend
```

Start the frontend in another terminal.

```bash
npm run dev:frontend
```

Open <http://localhost:5173>. Upload a WAV or record with your microphone, then click **Analyse**. You can export the results of the current session as CSV. Stop recording before switching sessions to keep the clip.

The included `rir_spoof_detector.pth` scores the first four seconds at 16 kHz, padding shorter clips. The score is not a calibrated probability or proof of manipulation.

Only the extra reverb option needs the VOiCES devkit. It adds the measured response of room 1, microphone 1 on top of the original acoustics. Extract the devkit to `VOiCES_devkit` in the repository root or set `VOICES_DIR` below.

### Configuration (optional)

Copy `.env.example` to `.env` in the repository root and edit the values as needed.

```dotenv
VOICES_DIR="E:/Datasets/VOiCES_devkit"
RIR_CHECKPOINT=rir_spoof_detector.pth
```

Restart the backend after editing `.env`. If port 3001 is busy, set `PORT` to a free port and restart both the backend and frontend.

For Python commands, use `uv run --no-sync --env-file .env python -m ...` to load it. Command-line options take precedence over shell variables, then `.env`, then project defaults. Relative paths in `.env` start at the repository root.

## Python tools

After installing the CPU or CUDA environment, score a WAV from the repository root.

```bash
uv run --no-sync python -m analysis predict recording.wav
```

`python -m model` prepares data and trains detectors. `python -m analysis` works with recordings and saved weights. For options, add `--help` to either command or a subcommand.

To score several files with one model, run `uv run --no-sync python -m analysis batch a.wav b.wav`. Each input gets a JSON line in order. A bad recording gets an error line, the rest still run, and the command exits with a nonzero status.

For longer files, [compare four-second windows offline](docs/windows.md). The app still uses the first window.

### Checkpoints

Run `uv run --no-sync python -m analysis inspect` to check the selected weights. Add `--checkpoint path/to/model.pth` to inspect another file.

The included CNN stores plain weights, so the tool labels its settings as assumed. New checkpoints also store the architecture, audio settings, decision threshold, training seed and best validation result. The app reads both formats. It rejects incompatible settings before scoring.

For new files, use `load_detector` from `model.inference` or the commands above. If you need the tensors alone, use `read_checkpoint(path).state_dict` from `model.checkpoints`. Training with `--init-weights` starts a fresh optimizer.

### Dataset and training (optional)

Already have paired recordings? [Import them from CSV](docs/datasets.md) and check the speaker and room splits with `python -m model audit DATASET`. For a small [LibriRIR-100 diagnostic](docs/dataset-notes.md), you only need the bundled checkpoint and internet access.

Download and extract the [VOiCES devkit](https://iqtlabs.github.io/voices/downloads/) ([direct download](https://lab41openaudiocorpus.s3.us-east-1.amazonaws.com/VOiCES_devkit.tar.gz), 27.5 GiB compressed, CC BY 4.0). Alternatively, download with `aws s3 cp --no-sign-request s3://lab41openaudiocorpus/VOiCES_devkit.tar.gz .`.

Replace `path/to/VOiCES_devkit` with the directory containing `references`, `source-16k` and `distant-16k`. Omit `--voices-dir` if you use the default directory or have loaded `VOICES_DIR`.

Prepare and evaluate 20 pairs per split. The last command adds a second room response to one recording.

```bash
uv run --no-sync python -m model prepare --voices-dir "path/to/VOiCES_devkit" --output-dir .temp/voices-small --limit-per-split 20
uv run --no-sync python -m analysis evaluate .temp/voices-small
uv run --no-sync python -m analysis apply-rir .temp/voices-small/test/real/real_00000.wav .temp/extra-room.wav --voices-dir "path/to/VOiCES_devkit"
```

Omit `--limit-per-split` for the full dataset. Use fresh output paths. The optional `augment` step keeps each original pair and adds three versions with matching babble, music and TV noise.

```bash
uv run --no-sync python -m model augment --voices-dir "path/to/VOiCES_devkit" --input-dir .temp/voices-small --output-dir .temp/voices-broad
```

For CUDA 12.6 training, first run `uv sync --locked --extra cu126`. Training needs at least two training speakers and separate test speakers. It saves the checkpoint with the best validation score.

```bash
uv run --no-sync python -m model train --dataset-dir .temp/voices-broad --output .temp/experiment.pth --epochs 15
uv run --no-sync python -m analysis evaluate .temp/voices-broad --checkpoint .temp/experiment.pth --mode short --csv .temp/short.csv
```

To compare `cnn`, `temporal-cnn`, `mlp` and `ac-gan`, start with [the validation-only workflow](docs/comparison.md). It keeps test predictions out of model selection.

Use `--checkpoint` with `predict` or `evaluate` to try different weights for one run. Evaluation modes are `standard`, `short` (2.3 seconds) and `leading_silence` (one second of silence first). Small runs are useful for checking the pipeline. Their scores may include audio used to train the checkpoint, and VOiCES covers limited rooms and microphone positions.

### LIACS computing

Prefer an available [student workstation](https://rel.liacs.nl/LLW). Use [REL compute servers](https://rel.liacs.nl/compute) if more resources are needed. Check `w`, `nvidia-smi` and free space. Keep the environment and datasets in `/local/$USER` or `/scratch/$USER`, and use the shared uv cache where possible. Select one available GPU with `CUDA_VISIBLE_DEVICES`. Use SLURM on scheduled nodes and save checkpoints/results to durable storage.

## Development

### Application

- `backend/server.js` starts the API. In `backend/src/`, `routes.js` handles requests and `audio.js` manages temporary files. `python.js` runs `python -m analysis predict` or `python -m analysis apply-rir`.
- `frontend/src/App.jsx` connects the active session to the player, recorder and results. Look in `audio/` for recording and waveform code, `sessions/` for the queue and CSV export, and `api/` for uploads.
- `shared/audioApi.mjs` defines the routes, the 100 MiB upload limit and the prediction fields used on both sides.

For faster repeat predictions, set `RIR_REUSE_MODEL=1` in the root `.env` and restart the backend. The backend then queues prediction requests across tabs and keeps a single Python process for up to 60 seconds of inactivity. Restart the backend after replacing weights. Leave this setting out to launch a fresh process for every prediction. Extra reverb always runs separately.

Each browser tab sends one prediction at a time across its sessions. Removing a waiting file skips its upload. A prediction already running on the server finishes in the background.

### Python

Each package parses arguments in `cli.py`. The analysis commands live in `analysis/tasks/` and share the detector with `model/`.

- `model/audio/` prepares waveforms and log-mel features. `model/training/` runs the training loop.
- `model/architectures/` contains the default `cnn` and three experimental detectors. Register a new constructor in `__init__.py` to select it with `--architecture` for training, prediction and evaluation. Each network returns one logit per clip.
- `model/voices/` reads the devkit. Other datasets can use the same paired WAV directories and CSV files defined in `model/data/layout.py`.

### Checks

```bash
npm run build
npm run format:check
uv run --no-sync ruff check analysis model
uv run --no-sync mypy
```

Use `npm run format` and `uv run --no-sync ruff format analysis model` for formatting. Keep datasets and experimental checkpoints outside Git, and commit updated lockfiles when dependencies change. npm workspaces share one root `package-lock.json`. Add frontend packages with `npm install <package> --workspace frontend`.
