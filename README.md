# EchoTrace • Ecological Listening Baseline

Use only if external data, pretrained encoders, and AI-assisted code are allowed. For educational, noncommercial evaluation. Keep this folder intact. Run commands inside the extracted project root.

## Architecture Overview
EchoTrace now offers **two interfaces** sharing the exact same original models (`audio_model.npz`, `image_model.npz`, `frog_model.npz`), cached feature sets, and ONNX encoders (`yam.onnx`, `dino.onnx`):

1. **Cinematic Web App (`frontend/` + `backend/` via `api.py`)**: React + TypeScript + Vite + Framer Motion + GSAP/ScrollTrigger + Lenis served by a modular Starlette/Uvicorn backend (`backend/api`, `backend/models`, `backend/services`, `backend/schemas`, `backend/utils`, `backend/tests`).
2. **Original Streamlit Baseline (`app.py`)**: Preserved unmodified alongside `infer.py`, `train.py`, `features.py`, `data.py`, `prepare.py`, `clusters.py`, and `custom.py`.

## Documentation
- [BACKEND_AUDIT.md](BACKEND_AUDIT.md) — audit findings, gaps fixed, and scientific limitations
- [API_DOCUMENTATION.md](API_DOCUMENTATION.md) — full endpoint reference, provenance tags, and schemas
- [MODEL_CARD.md](MODEL_CARD.md) — model details, labels, and honest boundaries
- [MODEL_EVALUATION_REPORT.md](MODEL_EVALUATION_REPORT.md) — exact reproduced metrics, confusion matrices, and calibration trade-offs

## Installation & Setup
1. Install Python dependencies (Python 3.12 recommended; Python 3.13 verified):
   ```powershell
   python -m pip install -r requirements.txt
   ```
2. Ensure `ffmpeg -version` works (Windows: `winget install Gyan.FFmpeg` and reopen terminal).
3. Cache and SHA-256 verify external ONNX encoder weights (~100 MB, downloaded once while online):
   ```powershell
   python -c "from features import encoder; encoder('audio'); encoder('image')"
   ```
   The backend will **not** auto-download weights during startup; if missing, `GET /api/health` reports exactly which file is missing.
4. *(Optional, for rebuilding the React UI)*:
   ```powershell
   cd frontend
   npm install
   npm run build
   cd ..
   ```

## Environment Variables (Optional)
- `ECHOTRACE_CORS_ORIGINS`: Comma-separated allowed origins (defaults to localhost/127.0.0.1 on ports 8000 and 5173)
- `ECHOTRACE_MAX_AUDIO_BYTES`: Default `26214400` (25 MB)
- `ECHOTRACE_MAX_IMAGE_BYTES`: Default `15728640` (15 MB)
- `ECHOTRACE_MAX_AUDIO_DURATION_S`: Default `300`
- `ECHOTRACE_FFMPEG_TIMEOUT_S`: Default `30`
- `ECHOTRACE_INFERENCE_TIMEOUT_S`: Default `45`
- `ECHOTRACE_LOG_LEVEL`: Default `INFO`

## Running the Application
- **Start the unified API + cinematic web app (`http://127.0.0.1:8000`)**:
  ```powershell
  python -m uvicorn api:app --host 127.0.0.1 --port 8000
  ```
- **Run React dev server with API proxy** (in a second terminal):
  ```powershell
  cd frontend
  npm run dev
  ```
- **Run the original Streamlit dashboard**:
  ```powershell
  python -m streamlit run app.py
  ```
- **CLI inference**:
  ```powershell
  python infer.py "path/to/clip.wav"
  ```
- **Retrain classifiers from cached features** *(overwrites model/metrics files — back up first)*:
  ```powershell
  python train.py
  ```
- **Cluster queued/ambiguous evaluation items**:
  ```powershell
  python clusters.py
  ```

## Testing
```powershell
python -m compileall -q backend api.py
python -m unittest backend.tests.test_backend -v
```

## Troubleshooting
- **Missing `yam.onnx` or `dino.onnx`**: Run step 3 above while online, or copy verified files into the project root.
- **Port 8000 already in use**: Stop any existing `uvicorn` process or launch with `--port 8001`.
- **Frog audio uploads**: `frog_model.npz` consumes **22 pre-extracted ordered UCI Anuran MFCC features only** via `POST /api/predict/frog`; it does not classify arbitrary raw audio.

## Model Scope & Limitations
- Audio (`audio_model.npz`): closed macro-F1 `0.9306`, confidence AUROC `0.9531`.
- Image (`image_model.npz`): closed macro-F1 `0.7222`, confidence AUROC `0.7719`, known false-positive review rate `62.5%` (`10/16`).
- Frog (`frog_model.npz`): closed macro-F1 `0.4944`, confidence AUROC `0.6727`, known false-positive review rate `63.0%` (`836/1327`).
- **Low confidence or high centroid distance flags an unfamiliar observation for expert review — it does not prove a newly discovered species.**

## Sources and Attribution
- Karol J. Piczak, ESC-50, https://github.com/karolpiczak/ESC-50 (CC BY-NC).
- UCI Anuran Calls (MFCCs), Juan G. Colonna and collaborators, https://archive.ics.uci.edu/dataset/406/anuran+calls+mfccs (CC BY 4.0).
- Beery, Van Horn and Perona, Caltech Camera Traps, https://lila.science/datasets/caltech-camera-traps (CDLA Permissive).
- Google YAMNet, https://huggingface.co/zeropointnine/yamnet-onnx and Meta DINOv2 Small, https://huggingface.co/onnx-community/dinov2-small.
