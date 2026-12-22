# EchoTrace — Model Validation Comparison

All baselines and candidates are registered in [backend/ai/lab.py](backend/ai/lab.py) with live SHA-256 checksums, split provenance, and side-by-side comparison on identical inputs.

| Model ID | Role | Modality | Validation Tier | Closed Macro F1 | Calibration (ECE) | Best OOD AUROC [95% CI] | PR-AUC [95% CI] | Status |
| --- | --- | --- | --- | :---: | :---: | :---: | :---: | --- |
| `audio_baseline_v1` | Baseline | Audio (YAMNet) | Held-out fold 5 (`n=32/40`) | 0.9306 | 0.2036 | 0.9531 `[0.8847, 1.0]` | 0.9384 `[0.8392, 1.0]` | **Active** |
| `audio_baseline_v1` | Baseline | Audio (YAMNet) | Outer 5-fold CV (`n=160`) | 0.8687 ± 0.0789 | 0.1593 | — | — | Reference CV |
| `audio_candidate_v2` | Candidate | Audio (YAMNet) | Held-out fold 5 (`T=0.5743`, raw `q20`) | 0.9306 | **0.0817** | **0.9563** `[0.8875, 1.0]` | **0.9408** `[0.8402, 1.0]` | **Not promoted** (TPR dropped 72.5% → 50.0% due to unscaled floor) |
| `image_baseline_v1` | Baseline | Image (DINOv2) | Original split (11 overlapping sites) | 0.7222 | 0.2778 | 0.7719 `[0.6037, 0.9099]` | 0.8802 `[0.7654, 0.9736]` | **Active** |
| `image_baseline_v1` | Baseline | Image (DINOv2) | **Site-disjoint 5-fold CV (`n=80`)** | **0.5820** | — | — | — | Honest baseline |
| `image_candidate_v2` | Candidate | Image (DINOv2) | Held-out (`C=5.0`, `T=0.9548`) | 0.7222 | 0.2705 | 0.7859 | 0.8974 | **Rejected** (degenerate proxy threshold) |
| `frog_baseline_v1` | Baseline | Frog (22 MFCCs) | Held-out syllables (`n=1327/262`) | 0.4944 | 0.1678 | 0.6727 `[0.6456, 0.7012]` | 0.2124 `[0.1886, 0.2432]` | **Active (tabular only)** |
| `frog_baseline_v1` | Baseline | Frog (22 MFCCs) | Recording-level (`n=8` recs) | 6/8 (75.0%) | — | — | — | Honest baseline |
| `frog_baseline_v1` + Mahalanobis | OOD upgrade | Frog (22 MFCCs) | Held-out / LOSO CV | — | — | **0.7479** `[0.7172, 0.7793]` / **0.8913 LOSO** | **0.4181** `[0.3598, 0.4835]` | **Validated OOD scorer** |
| `frog_candidate_v2_svc` | Candidate | Frog (22 MFCCs) | Group-CV (`n=5606`) / Held-out | 0.7049 CV / **0.4244** test | 0.1850 | 0.6845 | 0.2265 | **Not promoted** (session-shift regression) |

### External Field-Data Validation Status
- **Audio, Image, Frog:** **Not performed.** No independent field-collected test set is included in this repository. Do not claim field-ready accuracy.
