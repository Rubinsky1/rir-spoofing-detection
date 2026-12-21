# RIR spoofing detection

Did the room acoustics come from a physical recording or a digitally added room impulse response (RIR)? Our detector scores the first four seconds of speech. A high score suggests added reverb. It cannot prove manipulation.

## Run locally

Use [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org/) 24. Run these commands from the repository root.

```sh
uv sync --locked --extra cpu
npm ci
npm start
```

Open <http://127.0.0.1:3001>. Upload a WAV or record, then choose **Analyse**. The `demo` CNN is included. For the optional **extra RIR** button, run `uv run --no-sync rir.py fetch-rir` and reload.

## Check a recording from the terminal

The six [evaluated checkpoints](RESULTS.md) are included. For a CPU-only check, run `uv sync --locked --extra cpu` once. You can skip Node.js and the VOiCES download.

```sh
uv run --no-sync rir.py inspect -c temporal-cnn-42
uv run --no-sync rir.py predict -c temporal-cnn-42 clip.wav
uv run --no-sync rir.py windows -c temporal-cnn-42 clip.wav
```

Replace `clip.wav` with your own recording. `predict` scores the first four seconds on a 0&mdash;100 scale. `windows` compares the first window, mean score and majority vote offline, with scores on a 0&mdash;1 scale. A score of 50 (0.5) or higher gives a spoof prediction.

## Train a detector

For an NVIDIA GPU on Linux or Windows (x86-64), replace the CPU setup with `uv sync --locked --extra cu132` (CUDA 13.2) or `uv sync --locked --extra cu126` (CUDA 12.6). Training needs no Node.js.

```sh
uv run --no-sync rir.py prepare voices --download --limit 20 --name pilot
uv run --no-sync rir.py augment pilot
uv run --no-sync rir.py audit pilot-noise
uv run --no-sync rir.py train pilot-noise trial --epochs 2
uv run --no-sync rir.py evaluate pilot-noise -c trial --mode all --save trial
```

- **Already have [VOiCES](https://iqtlabs.github.io/voices/downloads/)?** Link the folder containing `references`, `source-16k` and `distant-16k` at `data/raw/voices`. The command reuses it.
- **New download?** Allow 68 GiB free for download and extraction. The limit selects pairs per split after the full 27.5 GiB download. Repeat an interrupted download to resume.
- **Full run?** Omit `--limit`, use fresh names and compare validation results before evaluating the chosen model on test speakers. Noise variants share their source. Rooms and microphones can overlap.
- **Other detectors?** Add `--arch temporal-cnn`, `--arch mlp` or `--arch ac-gan` to training. The [GAN](https://proceedings.mlr.press/v70/odena17a.html) generates features during training. Only its discriminator scores recordings.
- **Try the weights?** Run `npm start -- --checkpoint trial` or `uv run --no-sync rir.py predict clip.wav -c trial`.

## Where things go

To use an existing devkit on Linux, link it before preparing pairs.

```sh
mkdir -p data/raw
ln -s /absolute/path/to/VOiCES_devkit data/raw/voices
```

| Directory           | Contents                                        |
| ------------------- | ----------------------------------------------- |
| `data/raw/`         | Downloads or links to existing collections      |
| `data/datasets/`    | Prepared pairs and their metadata               |
| `data/checkpoints/` | Six included checkpoints and your training runs |
| `data/reports/`     | Local evaluations, audits and rendered WAVs     |
| `data/report/`      | Generated tables, notes and figures             |

Run `uv run --no-sync rir.py status` for names or `uv run --no-sync rir.py --help` for commands.

## Other datasets

- `uv run --no-sync rir.py prepare libririr` downloads ten [LibriRIR-100](https://huggingface.co/datasets/mandipgoswami/LibriRIR-100) pairs. Run `uv run --no-sync rir.py evaluate libririr`. This compares clean and convolved speech without physical room recordings.
- For local WAV or FLAC pairs, put `pairs.csv` in `data/raw/lab/` and run `uv run --no-sync rir.py prepare lab`. Use relative filenames, separate test speakers and at least two training speakers. Test-only collections can omit room and mic. For clean diagnostics use `clean_file,convolved_file` as the last two columns and only `test` rows.

```csv
split,source,speaker,room,mic,real_file,spoofed_file
train,a,1,hall,1,a.wav,a-wet.wav
train,b,2,hall,1,b.wav,b-wet.wav
test,c,3,hall,1,c.wav,c-wet.wav
```

## View the VOiCES results

After the CPU setup, run `uv run --no-sync rir.py report` and open `data/report/RESULTS.md`. This uses the [saved summary](data/voices-summary.json) of our six runs. It works offline without downloading VOiCES or running the models.

For figures, add the `report` extra to your environment. Keep your CUDA extra in place of `cpu` if you use one.

```sh
uv sync --locked --extra cpu --extra report
uv run --no-sync rir.py report
```

To calculate the tables from your own evaluations, follow the [full run](RESULTS.md#repeat-the-evaluation). Passing a folder after `report` tells it to read that folder's `reports/` and `checkpoints/`.
