# RIR Spoofing Detection

Audio Processing & Indexing final project. We use a CNN to detect whether room acoustics were digitally added to a speech recording.

## Run the application

Requirements: [Node.js](https://nodejs.org/) 24 LTS (or compatible 22/26 LTS), npm and [uv](https://docs.astral.sh/uv/getting-started/installation/).

From the repository root:

```bash
uv sync --locked --extra cpu
npm ci
npm run dev:backend
```

In another terminal:

```bash
npm run dev:frontend
```

Open <http://localhost:5173>. Upload a WAV or record audio using your microphone. Allow microphone access in your browser when prompted. Completed analyses can be exported as CSV.

To record with extra reverberation, place the extracted VOiCES devkit in `VOiCES_devkit` at the repository root, or set `VOICES_DIR` to its location (see Configuration below). This adds the measured RIR from room 1, microphone 1 to an existing microphone recording; it does not replace the original room acoustics. Normal recording and analysis do not require VOiCES.

The included `rir_spoof_detector.pth` is the improved checkpoint. Set `RIR_CHECKPOINT` to use another compatible checkpoint. The model analyses the first four seconds, resampling to 16 kHz and padding shorter clips. Its score is not a calibrated probability or proof of manipulation.

### Configuration (optional)

Copy `.env.example` to `.env` in the repository root and edit the values as needed. For example:

```dotenv
VOICES_DIR="E:/Datasets/VOiCES_devkit"
RIR_CHECKPOINT=rir_spoof_detector.pth
```

The backend loads `.env` automatically on startup; restart it after changes. For Python commands run separately, add `--env-file .env` to `uv run --no-sync` to load the same file. Without `.env`, VOiCES defaults to `VOiCES_devkit` at the repository root. Environment variables set in your shell take precedence; explicit CLI path arguments override environment defaults. `.env` stays local and is ignored by Git.

## Dataset and training (optional)

Download and extract the [VOiCES devkit](https://iqtlabs.github.io/voices/downloads/) (27.5 GiB compressed, CC BY 4.0). You can [download the archive directly](https://lab41openaudiocorpus.s3.us-east-1.amazonaws.com/VOiCES_devkit.tar.gz) or use `aws s3 cp --no-sign-request s3://lab41openaudiocorpus/VOiCES_devkit.tar.gz .`.

The dataset can be on another drive. Replace `path/to/VOiCES_devkit` with the extracted directory containing `references`, `source-16k` and `distant-16k`.

```bash
uv run --no-sync python -m model.prepare_data --voices-dir "path/to/VOiCES_devkit" --output-dir .temp/voices-small --limit-per-split 20
uv run --no-sync python -m analysis.evaluate .temp/voices-small
```

If `VOICES_DIR` is configured in `.env`, you can omit `--voices-dir` when using `uv run --no-sync --env-file .env python -m model.prepare_data` or `model.augment_data`. Keep output paths explicit.

Omit `--limit-per-split` for the full dataset. Use new output paths for each run. Use `--mode short` or `--mode leading_silence` to check robustness. These diagnostic scores may include audio used in training the checkpoint.

To add matched babble, music and television noise (four times as many pairs including the originals):

```bash
uv run --no-sync python -m model.augment_data --voices-dir "path/to/VOiCES_devkit" --input-dir .temp/voices-small --output-dir .temp/voices-broad
```

For GPU training, first install the CUDA 12.6 environment instead of the CPU extra:

```bash
uv sync --locked --extra cu126
```

Train on prepared data, using a new checkpoint path:

```bash
uv run --no-sync python -m model.train_detector --dataset-dir .temp/voices-broad --output .temp/experiment.pth --epochs 15
```

Training uses speaker-separated validation and evaluates the best checkpoint on the test split. Small subsets need at least two training speakers and distinct test speakers. For a meaningful result use larger, representative splits. VOiCES still covers limited rooms and microphone positions.

### LIACS computing

Prefer an available [student workstation](https://rel.liacs.nl/LLW); use [REL compute servers](https://rel.liacs.nl/compute) if more resources are needed. Check `w`, `nvidia-smi` and free space. Keep the environment and datasets in `/local/$USER` or `/scratch/$USER`, and use the shared uv cache where possible. Select one available GPU with `CUDA_VISIBLE_DEVICES`. Use SLURM on scheduled nodes and save checkpoints/results to durable storage.

## Development

```bash
npm run build
npm run format:check
uv run --no-sync ruff check analysis model
uv run --no-sync mypy
```

Use `npm run format` and `uv run --no-sync ruff format analysis model` for formatting. Keep datasets and experimental checkpoints outside Git, and commit updated lockfiles when dependencies change. npm workspaces share one root `package-lock.json`; add frontend packages with `npm install <package> --workspace frontend`.

### Python modules

- `model/rir.py`: audio loading, RIR extraction and convolution.
- `model/prepare_data.py`, `model/augment_data.py`: dataset generation.
- `model/preprocessing.py`, `model/dataset.py`: features and labeled training examples.
- `model/detector.py`, `model/inference.py`: CNN and checkpoint inference.
- `model/train_detector.py`: training and validation.
- `analysis/`: command-line tools used by the backend and for evaluation.

Existing commands and the original detector imports remain supported.

### Code conventions

- Use `pathlib.Path` in Python and `node:path` in the backend. Default Python paths and the sample rate live in `model/config.py`. Relative environment overrides (`VOICES_DIR`, `RIR_CHECKPOINT`) are resolved from the repository root; explicit CLI paths are relative to the shell's working directory.
- Keep functions focused on one task. Aim to stay below roughly 30–40 cognitive complexity; extract helpers when they make the code easier to follow.
- Use short English docstrings or JSDoc and comments for decisions that are not obvious from the code. Keep the interface text English. Separate logical steps with blank lines.
- Keep model and preprocessing changes separate from cleanup commits so experimental results remain comparable.

Analysis requests are queued one at a time per browser page. The backend still loads the checkpoint for each request.
