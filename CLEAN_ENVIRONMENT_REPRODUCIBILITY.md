# EchoTrace — Clean-Environment Reproducibility Audit

Audit date: 2026-12-22

## 1. Current Local Verification Checklist
| Step | Status | Evidence |
| --- | :---: | --- |
| Python dependencies (`requirements.txt`) | **PASS** | `numpy`, `scipy`, `scikit-learn>=1.4` (`1.10.0` w/ `HDBSCAN`), `threadpoolctl`, `Pillow`, `onnxruntime`, `streamlit`, `matplotlib`, `adaption 0.21.0` |
| System prerequisite (`ffmpeg`) | **PASS** | `ffmpeg 9.0.1` on PATH (required for audio decoding) |
| External ONNX encoders (`yam.onnx`, `dino.onnx`) | **PASS locally / gitignored** | Present locally & SHA-256 verified; excluded from Git via `.gitignore` (`dino.onnx` is 84.43 MB, `yam.onnx` is 15.35 MB) |
| Automated tests (`test_backend`, `test_phase3_ai`, `test_phase4`) | **PASS** | `31 / 31` passed in `7.760s` |
| Benchmark scripts (`run_phase2`, `run_phase3`, `run_phase4_adaption`, `run_phase4_science`) | **PASS** | All execute cleanly and emit reproducible JSON/plots |
| Backend health (`backend.models.registry`) | **PASS** | `ok: True`, `encoders: {audio: True, image: True}`, `models: {audio: True, image: True, frog: True}` |
| Original Streamlit app (`app.py`) | **PASS** | Unmodified (SHA-256 intact), syntax & import verified |
| Frontend build (`frontend/`) | **PASS** | `tsc -b && vite build` succeeded cleanly |

## 2. Clean-Checkout Steps for External Evaluators
```powershell
python -m pip install -r requirements.txt
# Download & SHA-256 verify yam.onnx + dino.onnx once while online (~100 MB)
python -c "from features import encoder; encoder('audio'); encoder('image')"
# Run full automated tests
python -m unittest backend.tests.test_backend backend.tests.test_phase3_ai backend.tests.test_phase4 -v
# Start backend + built UI (after `cd frontend && npm install && npm run build`)
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

## 3. Git Tracking & Push Issues Identified
- **Tracked commit `07bab8c`** on branch `main` includes Phases 1–3 (105 files).
- **Not yet committed to Git:** Phase 4 & Final Audit files (`backend/ai/{acoustic,ecological,multimodal,ssl_clustering}.py`, `backend/integrations/`, `backend/tests/test_phase4.py`, `experiments/adaption/`, `experiments/run_phase4_*.py`, `experiments/phase4_science_results.json`, and Phase 4 / Audit Markdown reports).
- **GitHub push blocked:** Remote `https://github.com/727824TUIT124-svg/Echo.git` returned **HTTP 403** under cached `m-dan686` credentials. Grant collaborator access or switch to `727824TUIT124-svg` before running `git add . && git commit && git push -u origin main`.
- **Minor hygiene gap:** `scikit-learn 1.10.0` emits `FutureWarning` that `LogisticRegression(C=...)` is deprecated in favor of `alpha=1/C` (does not affect numerical results).
