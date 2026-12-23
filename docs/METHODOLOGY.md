# EchoTrace — Scientific Methodology & System Architecture

## 1. Architecture Overview (Active Implementation)
```text
[ Audio / Image / 22-MFCC Vector ] ──▶ [ Starlette ASGI API + Input Validation ]
                                                │
                  ┌─────────────────────────────┴─────────────────────────────┐
                  ▼                                                           ▼
        [ YAMNet ONNX (1024-D) ]                                   [ DINOv2 ONNX (384-D) ]
                  │                                                           │
                  └──────────────► [ Production Baseline Head ] ◄─────────────┘
                            (LogReg + MSP / Centroid Dist / Margin)
```
*(Active API framework is **Starlette** served via **Uvicorn** through `api.py` / `backend/api/app.py`. The remote FastAPI prototype is archived separately under `legacy/remote_echotrace/`.)*

## 2. Production vs. Experimental Capabilities
- **Live Production Inference (`backend/services/inference.py`):**
  - Uses original baseline classifiers (`audio_model.npz`, `image_model.npz`, `frog_model.npz`) with `novelty_method = "msp_centroid_margin"` (`is_experimental = false`).
  - Frog classifier accepts **22 ordered tabular UCI Anuran MFCC features only** — NOT raw uploaded audio.
- **Offline Experimental Research Modules (`backend/ai/`):**
  - `openset.py`: Temperature-MSP, Ledoit-Wolf Mahalanobis, Cosine, Energy scoring (not substituted into live upload path without calibrated promotion).
  - `multimodal.py`: Evidence-prioritization engine only. No paired wildlife audio+image benchmark is bundled; `verified_same_event` and `paired_event_validated` are always `false`, and `fused_confidence` is a heuristic priority score (NOT a calibrated probability).
- **Synthetic Monitoring Pipeline (`backend/ai/ghost_population/`):**
  - Fold-specific `SimpleImputer(strategy="median", add_indicator=True)` + `StandardScaler` inside sklearn pipelines (zero cross-split CAL/BLIND distribution leakage).
  - Informative-only naive baseline aggregation (zero-effort or missing-detector rows never contaminate `naive_det_rate` or convert missing data to absence).
  - Site-cluster bootstrap CIs (`resampling_unit = "site_cluster"`, `n_clusters = 60`, `seed = 42`).
  - Uncertainty intervals (`psi_spread_low`, `psi_spread_high`) are **heuristic ensemble-spread bands**, NOT statistically calibrated 95% CIs.
  - `loss_risk_score = psi_w0 * (1 - psi_w3)` is a **heuristic marginal risk score**, NOT a calibrated occupancy-transition or extinction probability.
  - Temporal trends classify pairs missing informative data in W0 or W3 as `insufficient_observations`.
  - MILP optimizer (`scipy.optimize.milp` / HiGHS) optimizes heuristic stakeholder weights (`0.45 info, 0.40 loss_risk_score, 0.15 obs_failure_risk`) with infeasibility checks, baseline comparisons, and weight-sensitivity analysis.
- **Optional Cloud Integration (`backend/integrations/adaption/`):**
  - `adaption 0.21.0` SDK integrated; **cloud training status is `NOT EXECUTED`** (`ADAPTION_API_KEY` not configured). Local TF-IDF baseline uses site-grouped `GroupKFold(n_splits=5)` + scenario `LeaveOneGroupOut` and is explicitly tagged `local_baseline_not_adaption_trained`.

## 3. Open-Set Outcomes & Scientific Honesty
1. `known`: Top score ≥ floor, centroid distance ≤ threshold, top-two margin ≥ margin threshold, biological label.
2. `unfamiliar_review`: Top score < validation floor (flagged for expert review; **never** confirms a new species).
3. `noise` / `empty_frame`: Matches environmental interference or blank frame class passing thresholds.
4. `ambiguous`: Centroid distance > threshold, narrow margin, or short/silent audio window.
