# RIR Spoofing Detection

A web interface for detecting whether room acoustics were digitally added to audio. Upload, play and analyse audio files. The interface uses the trained CNN to return a spoofing score and prediction. The score is not a calibrated probability.

## Getting started

Requirements: [Node.js](https://nodejs.org/) 24 LTS (22.12+ on 22.x or 26.x also supported), npm and [uv](https://docs.astral.sh/uv/getting-started/installation/). Python 3.13 is the project default; uv can install it automatically.

From the repository root:

```bash
uv sync --locked --extra cpu
npm ci
```

Obtain the trained checkpoint from the team and place it at `model/rir_spoof_detector.pth` (keep it outside Git). The supplied `rir_spoof_detector.pth.zip` is already a PyTorch checkpoint; rename or copy it rather than extracting it. Alternatively, set `RIR_CHECKPOINT` to its path (absolute or relative to the repository root).

Start the backend (port 3001):

```bash
npm run dev:backend
```

In a second terminal, start the frontend:

```bash
npm run dev:frontend
```

Open <http://localhost:5173>. Use WAV files for the demo. The detector resamples to 16 kHz and uses the first four seconds (zero-padding shorter clips).

To run the same detector without the web interface, from the repository root:

```bash
uv run --no-sync python -m analysis.analyse path/to/audio.wav
```

## Development

Run these commands from the root:

```bash
npm run build
npm run format:check
uv run --no-sync ruff check analysis model
uv run --no-sync mypy
```

Use `npm run format` and `uv run --no-sync ruff format analysis model` to format code. These commands use the already-synced Python environment (CPU or CUDA). Commit lockfiles when dependencies change. npm workspaces share one root `package-lock.json`; add frontend packages with `npm install <package> --workspace frontend`.

## Model training (optional)

The application needs the trained checkpoint for predictions, but does not need the training dataset.

### Dataset

Download the [VOiCES devkit](https://iqtlabs.github.io/voices/downloads/) (27.5 GiB compressed; allow extra disk space for extraction and generated clips). AWS CLI is optional. From the repository root, using `curl` (`curl.exe` in PowerShell) and `tar`:

```bash
mkdir .temp
curl --fail --location --continue-at - --output .temp/VOiCES_devkit.tar.gz https://lab41openaudiocorpus.s3.us-east-1.amazonaws.com/VOiCES_devkit.tar.gz

mkdir .temp/voices
tar -xzf .temp/VOiCES_devkit.tar.gz -C .temp/voices
```

Skip `mkdir` for existing directories. Re-run the curl command to resume an interrupted download. Check for `.temp/voices/VOiCES_devkit/references/train_index.csv`. The devkit contains source speech, distant recordings and room-response recordings (not pre-labeled spoofed speech). See the [dataset README](https://iqtlabs.github.io/voices/Lab41-SRI-VOiCES_README/) for details and attribution (CC BY 4.0).

### Small development experiment

From the repository root (with a synced CPU or CUDA environment and the existing checkpoint):

```bash
uv run --no-sync python -m model.prepare_data --voices-dir .temp/voices/VOiCES_devkit --output-dir .temp/voices-small --limit-per-split 20 --seed 42
uv run --no-sync python -m analysis.evaluate .temp/voices-small --csv .temp/voices-scores.csv
```

The first command creates up to 20 matched real/spoofed pairs per split; the second reports predictions for the test split without retraining. Existing output directories and score CSVs are not overwritten. Choose new paths for repeated experiments. These scores are diagnostic, not independent test results, because the checkpoint's training/validation overlap is unknown.

For full preparation, omit `--limit-per-split` and `--output-dir` to generate `model/dataset_voices`. Keep these assets outside Git. The default source path is `model/VOiCES_devkit_unzip/VOiCES_devkit`; use `--voices-dir` for any other location.

### Training

From `model/`, for CPU training (sync once before running; use a different source path if needed). Skip preparation if the full `model/dataset_voices` already exists:

```bash
uv sync --locked --extra cpu
uv run --no-sync python -u prepare_data.py --voices-dir ../.temp/voices/VOiCES_devkit
uv run --no-sync python -u train_detector.py
```

For NVIDIA GPU training on x86-64 Linux or Windows, use the CUDA 12.6 extra instead (requires a compatible NVIDIA driver):

```bash
uv sync --locked --extra cu126
uv run --no-sync python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()"
uv run --no-sync python -u prepare_data.py --voices-dir ../.temp/voices/VOiCES_devkit
uv run --no-sync python -u train_detector.py
```

The CPU and CUDA extras are mutually exclusive. Switching extras changes the project environment; do not switch while training is running. The backend uses the environment already installed by `uv sync`. The CUDA extra uses PyTorch 2.14.1 and TorchAudio 2.11.0. Validate it against the original PyTorch 2.9.1 training environment and existing checkpoint.

Training saves the best checkpoint as `model/rir_spoof_detector.pth`, overwriting that file. Back up the existing demo checkpoint before training. Keep it and the datasets outside Git; obtain the existing checkpoint from the team if needed.

### University compute (LIACS, optional)

Prefer an available [LIACS student workstation (LLW)](https://rel.liacs.nl/LLW) with an NVIDIA GPU. Use a larger [REL compute server](https://rel.liacs.nl/compute) only if additional resources are needed. See the [SSH access guide](https://rel.liacs.nl/general/ssh-access) for connecting remotely. Check `w` on student workstations and `nvidia-smi` before running experiments; follow the REL fair-use rules.

Clone or transfer the desired Git revision into `/local/$USER/` (or `/scratch/$USER/` where available). Check free space and `uv cache dir`; keep the repository and environment on the same filesystem as the shared cache. Avoid storing large datasets or environments in the quota-limited home directory.

From the repository root, select one available GPU (for example GPU 0) and install the locked training environment:

```bash
export CUDA_VISIBLE_DEVICES=0
uv sync --locked --extra cu126 --no-dev
uv run --no-sync python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda'))"
```

uv uses the project's Python 3.13 default; a separate CUDA toolkit or preinstalled PyTorch module is normally unnecessary with the CUDA wheels. The NVIDIA driver must be compatible. After a successful GPU check, use the training commands above from `model/` without repeating `uv sync`. Node.js is not needed for training.

Only download datasets when needed and sufficient space is available. Use SLURM on scheduled nodes. Local storage is temporary and not backed up: save checkpoints and results elsewhere, record the Git revision, data/split and training settings, and clean up unused files.

## Repository structure

- `frontend/`: React/Vite interface
- `backend/`: Node.js HTTP API
- `analysis/`: Python analysis entry point
- `model/`: Dataset preparation, CNN training and prediction
- `package.json`, `pyproject.toml`: Shared development setup
