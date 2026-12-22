# EchoTrace Backend Audit Report

Audit date: 2026-12-22  
Scope: Original Python/Streamlit kit (`app.py`, `infer.py`, `train.py`, `features.py`, `data.py`, `prepare.py`, `clusters.py`, `custom.py`), initial `api.py`, model artifacts (`*_model.npz`), cached feature archives (`*_features.npz`), ONNX weights (`yam.onnx`, `dino.onnx`), and `frontend/`.

## 1. Existing Working Functionality Preserved
- Original Streamlit interface (`app.py`) remains unmodified and import-verified.
- Original training pipeline (`train.py`, `prepare.py`, `data.py`, `clusters.py`, `custom.py`) and feature/inference modules (`features.py`, `infer.py`) remain unmodified.
- All three original classifier archives (`audio_model.npz`, `image_model.npz`, `frog_model.npz`) and all cached feature sets, metrics JSONs, prediction CSVs, and cluster CSVs remain unmodified (SHA-256 verified against baseline).
- External ONNX encoders `yam.onnx` and `dino.onnx` are present locally and match their exact SHA-256 digests from `features.py`:
  - `yam.onnx`: `1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19`
  - `dino.onnx`: `f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a`

## 2. Gaps & Issues Identified in Initial `api.py`
| Category | Finding | Resolution |
| --- | --- | --- |
| Missing original capability | No dedicated `/api/predict/audio`, `/api/predict/image`, or `/api/predict/frog` endpoints; no clip-level audio aggregation; no frog 22-feature inference endpoint. | Added all three modality endpoints + clip-level duration-weighted audio aggregation in `backend/services/inference.py` while keeping `/api/predict` backward-compatible. |
| Analytics & provenance | No endpoints for computed confusion matrices, precision/recall/PR-AUC, unknowns queue, or class distributions; no distinction between historical evaluation, cached predictions, and live inference. | Added `/api/metrics/{task}`, `/api/unknowns/{task}`, `/api/distribution/{task}` with explicit `provenance` tags (`historical_evaluation`, `cached_predictions`, `live_inference`). |
| Thread safety | Initial `api.py` mutated process-global working directory (`os.chdir(ROOT)`) on every request. | Removed `os.chdir`; all paths resolve against `ROOT_DIR` and ONNX session execution is guarded by per-encoder locks. |
| Model lifecycle | Initial `api.py` reloaded `.npz` models on every request and `/api/health` only checked `.exists()` instead of initializing sessions. | Implemented singleton `ModelRegistry` (`backend/models/registry.py`) with SHA-256 verification, real ONNX session initialization, startup warmup (no auto-download), and detailed per-model/encoder health. |
| Performance & timeouts | Blocking CPU/FFmpeg work ran directly on the event loop without subprocess or inference timeouts. | Offloaded inference/analytics to `anyio.to_thread.run_sync`, added `FFMPEG_TIMEOUT_S=30` and `INFERENCE_TIMEOUT_S=45`. |
| Input validation & security | No upload byte limits, no magic-byte/MIME checks, no PIL pixel/side limits, unvalidated `limit` query param (500 on non-int), permissive `allow_origins=["*"]`, and raw exception leakage. | Implemented `backend/utils/validation.py`, PIL decompression-bomb/side limits, env-driven CORS (`ECHOTRACE_CORS_ORIGINS`), security response headers, request IDs, and sanitized error messages. |
| Open-set schema clarity | Returned only raw `score`/`closest_prediction` without `novelty_score`, `margin`, `requires_review`, or human-readable explanation. | Added standardized fields in `backend/schemas/responses.py` while preserving all legacy fields for full frontend compatibility. |
| Frog capability honesty | Risk of presenting frog classifier as supporting raw audio. | Explicitly scoped `POST /api/predict/frog` to 22 ordered UCI MFCC features with `capability: "tabular_feature_vector_only"` and documented in UI + API. |

## 3. Scientific Limitations Flagged During Audit
- Closed-set macro-F1 varies sharply across tasks: Audio `0.9306`, Image `0.7222`, Frog `0.4944`.
- Image open-set floor (`0.7094`, tuned on `rabbit`/`squirrel` proxy classes) flags **38/40** unknowns (`95.0%`) but also falsely flags **10/16** known test images (`62.5%` FPR).
- Frog open-set rule flags **180/262** unknowns (`68.7%`) and **836/1327** known test rows (`63.0%` FPR). `AdenomeraAndre` had `0/372` correct test predictions.
- No bundled model establishes new species discovery; unfamiliar flags denote observations requiring expert bioacoustic or ecological review.
