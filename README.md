# RIR Spoofing Detection

A web interface for audio analysis. Upload one or more audio files, play them, and run the trained RIR spoofing detector. The score is the model's estimated probability of spoofing, not a calibrated guarantee.

## Getting started

Requirements: Node.js 20.19+ or 22.12+, npm and Python 3.13. The Python dependencies are listed in `requirements.txt`.

On Windows, create the Python environment in the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

The backend uses `rir_spoof_detector_broad.pth` in the repository root when available, falling back to `rir_spoof_detector.pth` or `rir_spoof_detector.pth.zip`. Set `RIR_MODEL_PATH` to override this selection. The backend uses `.venv` automatically when present; `PYTHON` can override the interpreter.

The detector analyses the first four seconds of an audio file, padding shorter recordings. Audio must be readable by `soundfile` (for example WAV or FLAC). Unsupported, empty, or completely silent audio returns an error.

Install the frontend dependencies (the backend has none):

```bash
cd frontend
npm install
```

Start the backend (port 3001):

```bash
cd backend
npm start
```

Start the frontend (in a second terminal):

```bash
cd frontend
npm run dev
```

Open the address printed by Vite (normally http://localhost:5173; it may use another port if 5173 is occupied).

Use **Opname starten** to record audio from your microphone, then **Opname stoppen** to add it to the current session as a WAV file. Allow microphone access when the browser asks. Switching sessions cancels an active recording. Recording requires localhost or HTTPS.

## Preparing data and training

Extract the complete VOiCES devkit archive into the repository root. The resulting directory must contain `VOiCES_devkit/references/train_index.csv`, `test_index.csv`, and the audio referenced by those index files. The archive is large and requires substantial free disk space.

From the repository root:

```powershell
tar -xzf VOiCES_devkit.tar.gz
.\.venv\Scripts\python model\prepare_data.py
.\.venv\Scripts\python model\train_detector.py
```

The preparation script writes `dataset_voices/`. Training writes `rir_spoof_detector_robust.pth` in the repository root without replacing the existing checkpoint. To initialize training from an existing checkpoint, add `--init-weights rir_spoof_detector.pth.zip`; `--epochs` and `--output` can also be specified.

Training augments both classes with random crops, shorter audio, leading silence, and noise. A deterministic speaker-based split of the training data selects the best checkpoint using per-class accuracy on standard, short, and leading-silence validation audio. The separate VOiCES test set is evaluated only after selection, with the same three conditions.

To try the resulting checkpoint, set `RIR_MODEL_PATH` to its absolute path before starting the backend. The old checkpoint remains the default. These tests use the same rooms and microphones as training; evaluate with independent real microphone recordings and spoofed examples before relying on the model in other environments.

## Repository structure

```
rir-spoofing-detection/
├── backend/
│   ├── package.json
│   └── server.js            # HTTP API: POST /api/analyse, runs the Python script
├── analysis/
│   └── analyse.py           # Loads the trained detector and analyses audio
├── model/
│   ├── prepare_data.py      # Creates paired real and spoofed recordings
│   └── train_detector.py    # Preprocessing, model definition and training
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.js       
    └── src/
        ├── main.jsx         
        ├── App.jsx          
        ├── App.module.css
        ├── index.css        
        ├── hooks/
        │   ├── useSessions.js   
        │   └── useWaveform.js   
        └── components/      
            ├── TopBar/          
            ├── SessionBar/      
            ├── Sidebar/         
            ├── ResultCard/      
            ├── Pickup/          
            ├── Player/          
            ├── Waveform/        
            └── AnalyseButton/   
```