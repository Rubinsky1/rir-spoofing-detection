# RIR Spoofing Detection

A web interface for audio analysis. Upload one or more audio files, play them, and run the trained RIR spoofing detector. The score is the model's estimated probability of spoofing, not a calibrated guarantee.

Recordings can be made normally or with an additional RIR from the local VOiCES devkit (room 1, microphone 1). The extra RIR is applied to an already recorded signal; it does not replace the room acoustics captured by the microphone.

The results panel can export the completed analyses of the active session as a semicolon-separated CSV file.

## Getting started

Requirements: Node.js 20.19+ or 22.12+, npm and Python 3.13. The Python dependencies are listed in `requirements.txt`.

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
Open http://localhost:5173. 

## Repository structure

```
rir-spoofing-detection/
├── backend/
│   ├── package.json
│   └── server.js            
├── analysis/
│   └── analyse.py           
├── model/
│   ├── prepare_data.py
│   └── train_detector.py    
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