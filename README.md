# EchoTrace — Multimodal AI for Biodiversity Discovery & Ecological Intelligence

Built for **OOTY HACKS 2026 — Mission 02: Beyond the Canopy** (and bonus mission **The Ghost Population**).

EchoTrace combines open-set bioacoustic classification, camera-trap visual screening, sampling-bias-corrected occupancy modeling, constrained field-verification optimization, genuine explainability, and an optional official **Adaption AI** SDK integration — while remaining **100% functional offline**.

---

## Repository Structure

```text
EchoTrace/
├── api.py                     # FastAPI-free Starlette/Uvicorn entrypoint shim
├── app.py                     # Original Streamlit baseline UI (preserved)
├── infer.py, train.py, ...    # Original CLI inference & training pipeline
├── *_model.npz, *_features.npz, *_metrics.json, *_predictions.csv, *_clusters.csv
├── backend/
│   ├── api/app.py             # Modular Starlette API server & security middleware
│   ├── models/registry.py     # Thread-safe model & ONNX session lifecycle manager
│   ├── schemas/responses.py   # Standardized open-set review response schema
│   ├── services/              # Preprocessing, inference & cached analytics
│   ├── utils/                 # Config, structured logging & input validation
│   ├── ai/
│   │   ├── openset.py         # MSP, Temp-MSP, Cosine, Mahalanobis, Energy
│   │   ├── lab.py             # Baseline vs. candidate model comparison lab
│   │   ├── explainability.py  # DINOv2 patch occlusion, audio FFT, frog log-odds
│   │   ├── acoustic.py        # Signal quality & noise-vs-fauna helpers
│   │   ├── ecological.py      # Taxonomy, temporal context & certainty penalties
│   │   ├── multimodal.py      # Experimental evidence fusion (conflict/missing safe)
│   │   ├── ssl_clustering.py  # Unsupervised PCA whitening & HDBSCAN/DBSCAN suite
│   │   └── ghost_population/  # Ingestion, cleaning, detection-bias, occupancy, trends, MILP
│   ├── integrations/adaption/ # Official adaption 0.21.0 SDK + CAL dataset + adapter
│   └── tests/                 # 41 automated unit, parity, inference & audit tests
├── frontend/                  # Cinematic React + TypeScript + Vite web application
├── data/ghost_population/     # Untouched raw CSVs for The Ghost Population mission
├── experiments/               # Saved JSON outputs, plots, candidates & Ghost CSV outputs
└── scripts/validation/        # Reproducible Phase 2–5.1 experiment & audit runners
```

---

## Quick Start

### 1. Install Dependencies
```powershell
python -m pip install -r requirements.txt
```
Ensure `ffmpeg -version` works for audio decoding (Windows: `winget install Gyan.FFmpeg`).

### 2. Cache External ONNX Encoders (Once While Online, ~100 MB)
`yam.onnx` and `dino.onnx` are excluded from Git via `.gitignore` and verified by SHA-256:
```powershell
python download_models.py
```
*(Or `python -c "from features import encoder; encoder('audio'); encoder('image')"`.)*

### 3. Run the Application
- **Cinematic web app + modular API** (`http://127.0.0.1:8000`; copy [`.env.example`](.env.example) to `.env` to override CORS/limits/Adaption key):
  ```powershell
  python -m uvicorn api:app --host 127.0.0.1 --port 8000
  ```
- **Rebuild frontend UI** (optional):
  ```powershell
  cd frontend
  npm install
  npm run build
  cd ..
  ```
- **Original Streamlit baseline**:
  ```powershell
  python -m streamlit run app.py
  ```
- **CLI single-file inference**:
  ```powershell
  python infer.py "path/to/clip.wav"
  ```

---

## Key Verified Benchmarks (No Fabricated Metrics)

### Core Specialist Models (Original Baselines Preserved Untouched)
| Modality | Validation Tier | Macro-F1 | Best OOD AUROC / PR-AUC | Key Caveat |
| --- | --- | :---: | :---: | --- |
| **Audio** (`YAMNet`) | Held-out Fold 5 / 5-Fold CV | `0.9306` / `0.8687±0.0789` | Hybrid PR-AUC **`0.9530`** | 7/10 missed unknowns collapse onto `rooster` in YAMNet space |
| **Image** (`DINOv2`) | Orig split / **Site-disjoint 5-Fold CV** | `0.7222` / **`0.5820`** | Hybrid **`0.8406` / `0.9393`** | 11/50 sites overlap original split; proxy floor FPR `62.5%` |
| **Frog** (`22 MFCCs only`) | Held-out syllables / Recording (`n=8`) | `0.4944` / `75.0% (6/8)` | L2-Mahal **`0.8868` / `0.7525`** | Tabular MFCC features only — **not raw audio** |

- Two-stage acoustic noise-vs-fauna pre-gate (5-fold CV): **`0.9742 ± 0.0248` F1** (`1/40` unknown fauna suppressed).
- DINOv2 4×4 patch occlusion consistency on sample bobcat frame: **horizontal-flip `r = 0.9937`**.

### The Ghost Population (5-Fold Site-Grouped CAL CV — 100% Offline)
- **Data Cleaning:** Resolved 12 habitat, 104 survey, and 1,037 detector duplicates; parsed **`213` string booleans** (`'true'`/`'false'`) and **`263` `%` strings**; clipped `200` out-of-range scores and `138` negative counts; reconciled `534` unique affected survey IDs (`91` invalid, `519` zero-effort, `76` overlap); `0` BLIND label leakage.
- **Detection-Bias Model:** `P(y=1|z=1)` ECE **`0.0156`**, ROC-AUC `0.7108`; `P(y=1|z=0)` ECE **`0.0011`**.
- **Primary Occupancy Model (`bayesian_detection_corrected`, non-double-counted):**
  - Brier **`0.0978 [0.0896, 0.1060]`** · LogLoss **`0.3136`** · ECE **`0.0132`** · ROC-AUC **`0.9379 [0.9283, 0.9471]`**
  - (vs. naive any-detection Brier `0.2449`, LogLoss `0.9672`, ECE `0.2321`, ROC-AUC `0.7440`)
- **Exact MILP Field-Verification Plan (`budget ≤ 30`, `≥ 2/region`):** HiGHS Optimal (`mip_gap = 0.0`), **`25` sites**, cost **`30/30`**, utility **`215.5204`** (vs. quota-greedy total-utility `104.97`, 500× random feasible mean `84.22 ± 12.87`).
- Outputs stored in `experiments/ghost_population/` (`BLIND_SITE_PREDICTIONS.csv`, `FIELD_VERIFICATION_PLAN.csv`, `occupancy_calibration.png`, `ghost_population_summary.json`).

---

## Adaption AI Integration (Optional Cloud)
The official **`adaption 0.21.0`** SDK is integrated in `backend/integrations/adaption/`. A deduplicated CAL-only ecological reasoning dataset (`110` unique rows, `0` duplicates, `0` BLIND leakage) is exported in `experiments/ghost_population/ghost_cal_adaption_dataset.jsonl`.

**Cloud execution status:** `NOT EXECUTED` (`ADAPTION_API_KEY` not configured in environment; zero credits consumed). To run estimate-only first:
```powershell
$env:ADAPTION_API_KEY = "pt_live_..."
python scripts/validation/run_phase5_ghost.py --execute-cloud
```

---

## Testing & Validation Scripts
```powershell
# Run full automated suite (41 tests)
python -m unittest backend.tests.test_backend backend.tests.test_phase3_ai backend.tests.test_phase4 backend.tests.test_ghost_population backend.tests.test_phase5_1 -v

# Reproducible experiment & audit pipelines
python scripts/validation/run_phase2.py
python scripts/validation/run_phase3.py
python scripts/validation/run_phase4_adaption.py
python scripts/validation/run_phase4_science.py
python scripts/validation/run_phase5_ghost.py
python scripts/validation/run_phase5_1_audit.py
```

---

## API Overview
- `GET /api/health` · `GET /api/overview` · `GET /api/metrics/{audio|image|frog}`
- `GET /api/predictions/{task}` · `GET /api/unknowns/{task}` · `GET /api/distribution/{task}` · `GET /api/clusters/{audio|image}`
- `POST /api/predict/audio` · `POST /api/predict/image` · `POST /api/predict/frog` (22 ordered UCI MFCC floats only) · `POST /api/predict`

## Known Limitations
- No external field-data evaluation or paired real multimodal benchmark is bundled.
- Unfamiliar observations (`unfamiliar_review` / `unfamiliar_biological`) require expert review and **never** establish confirmed new species discovery.
- Ghost Population results describe the supplied synthetic monitoring dataset.
- Adaption cloud training awaits `ADAPTION_API_KEY` and credit-estimate approval.

## Merged Remote History & Preserved Documentation
This repository preserves both independent EchoTrace histories (`512740c` local Phase 1–5.1 implementation and `fe92d3d` initial remote commit by `Arfan2803`) via an explicit unrelated-histories merge:
- **Retained at root:** [`download_models.py`](download_models.py), [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md), [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md), [`docs/REQUIREMENTS_CHECKLIST.md`](docs/REQUIREMENTS_CHECKLIST.md).
- **Preserved without module collisions:** [`legacy/remote_echotrace/`](legacy/remote_echotrace/) contains the parallel FastAPI/SQLite/Plotly/Leaflet prototype (`backend/*.py`, `frontend/*`, `start_echotrace.ps1`, `tests/test_api.py`) so it does not shadow active `backend/schemas/` or `backend/services/` packages or break `frontend/` TypeScript builds.
- **Excluded from tracking:** `frontend/node_modules/`, `frontend/dist/`, `*.tsbuildinfo`, `yam.onnx`, `dino.onnx`, `backend_data/`, and duplicate `backup_starter/` remain accessible in commit `fe92d3d` history.

## Attribution
ESC-50 (Karol J. Piczak, CC BY-NC) · UCI Anuran Calls MFCCs (Juan G. Colonna et al., CC BY 4.0) · Caltech Camera Traps (Beery, Van Horn & Perona, CDLA Permissive) · Google YAMNet ONNX · Meta DINOv2 Small ONNX.
