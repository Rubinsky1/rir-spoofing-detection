# RIR Spoofing Detection

A web interface for detecting whether room acoustics were digitally added to audio. Upload, play and analyse audio files. The CNN is implemented separately; the web interface still returns mock results.

## Getting started

Requirements: [Node.js](https://nodejs.org/) 24 LTS (22.12+ on 22.x or 26.x also supported), npm and [uv](https://docs.astral.sh/uv/getting-started/installation/). Python 3.13 is the project default; uv can install it automatically.

From the repository root:

```bash
uv sync --locked --extra cpu
npm ci
```

Start the backend (port 3001):

```bash
npm run dev:backend
```

In a second terminal, start the frontend:

```bash
npm run dev:frontend
```

Open <http://localhost:5173>.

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

The application does not need the training dataset to start.

### Dataset

Download the [VOiCES devkit](https://iqtlabs.github.io/voices/downloads/) (27.5 GiB compressed; allow extra disk space for extraction and generated clips). With the AWS CLI and `tar` installed, run from the root:

```bash
cd model
aws s3 cp --no-sign-request s3://lab41openaudiocorpus/VOiCES_devkit.tar.gz .
mkdir VOiCES_devkit_unzip
tar -xzf VOiCES_devkit.tar.gz -C VOiCES_devkit_unzip
```

Check that `VOiCES_devkit_unzip/VOiCES_devkit/references/train_index.csv` exists before preparing data. If the extraction directory already exists, skip `mkdir`.

### Training

From `model/`, for CPU training:

```bash
uv run --locked --extra cpu python -u prepare_data.py
uv run --locked --extra cpu python -u train_detector.py
```

For NVIDIA GPU training on x86-64 Linux or Windows, use the CUDA 12.6 extra instead (requires a compatible NVIDIA driver):

```bash
uv sync --locked --extra cu126
uv run --locked --extra cu126 python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()"
uv run --locked --extra cu126 python -u prepare_data.py
uv run --locked --extra cu126 python -u train_detector.py
```

The CPU and CUDA extras are mutually exclusive. Switching extras changes the project environment; do not switch while training is running. The backend uses the environment already installed by `uv sync`. The CUDA extra uses PyTorch 2.14.1 and TorchAudio 2.11.0. Validate it against the original PyTorch 2.9.1 training environment and existing checkpoint.

Training saves the best checkpoint as `model/rir_spoof_detector.pth`. Keep it and the datasets outside Git; obtain the existing checkpoint from the team if needed.

## Repository structure

- `frontend/`: React/Vite interface
- `backend/`: Node.js HTTP API
- `analysis/`: Python analysis entry point
- `model/`: Dataset preparation, CNN training and prediction
- `package.json`, `pyproject.toml`: Shared development setup
