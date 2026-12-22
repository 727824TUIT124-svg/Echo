# EchoTrace — Phase 3 Scientific Validation Report

Date: 2026-12-22  
Reproducible script: [experiments/run_phase3.py](experiments/run_phase3.py)  
Raw results JSON: [experiments/phase3_results.json](experiments/phase3_results.json)  
Plots:
- [experiments/plots/phase3_rooster_confusion.png](experiments/plots/phase3_rooster_confusion.png)
- [experiments/plots/phase3_image_site_and_occlusion.png](experiments/plots/phase3_image_site_and_occlusion.png)
- [experiments/plots/phase3_frog_recording_and_shift.png](experiments/plots/phase3_frog_recording_and_shift.png)

> **Integrity Guarantee:** Original model weights (`audio_model.npz`, `image_model.npz`, `frog_model.npz`) and encoders (`yam.onnx`, `dino.onnx`) remain untouched. **External field-data evaluation has NOT been performed** (no external field dataset is bundled).

---

## 1. Audio Model Validation & Rooster-Confusion Root Cause

### Baseline vs. `audio_model_candidate_v2.npz` (Identical Held-Out Samples: 32 known / 40 unknown)
| Metric | Baseline (`T=1.0`, `floor=0.4340`) | Candidate v2 (`T=0.5743`, `floor=0.5270`) | Delta |
| --- | :---: | :---: | :---: |
| Closed Accuracy | 0.9375 | 0.9375 | 0.0000 |
| Closed Macro F1 | 0.9306 | 0.9306 | 0.0000 |
| **Calibration Error (ECE)** | 0.2036 | **0.0817** | **-0.1219 (-60%)** |
| **AUROC [95% CI]** | 0.9531 `[0.8847, 1.0000]` | **0.9563 `[0.8875, 1.0000]`** | +0.0032 |
| **PR-AUC [95% CI]** | 0.9384 `[0.8392, 1.0000]` | **0.9408 `[0.8402, 1.0000]`** | +0.0024 |
| **Unknown Recall (TPR)** | **0.7250 (29/40)** | **0.5000 (20/40)** | **-0.2250** |
| Known FPR | 0.0625 (2/32) | 0.0312 (1/32) | -0.0313 |
| Head Latency (ms/sample) | 0.01627 | 0.01869 | +0.0024 ms |

**Critical Catch — Temperature/Threshold Mismatch:**  
`audio_model_candidate_v2.npz` applied **`T=0.5743`**, which *sharpens* softmax probabilities upward, while reusing **`floor=0.5270` computed from raw (`T=1.0`) validation scores**. Applying the sharpened probability to a raw-scale threshold **reduced** unknown recall from `72.5%` → `50.0%`! **Do NOT promote `audio_model_candidate_v2.npz` as saved.** Temperature scaling itself genuinely improved ECE (-60%) and AUROC/PR-AUC slightly; any future candidate must compute its quantile floor *after* applying `T`.

### Outer 5-Fold ESC-50 Validation (All 160 Known Clips)
- Fold 1: `0.7416` F1 | Fold 2: `0.8333` | Fold 3: `0.9683` | Fold 4: `0.8698` | Fold 5: `0.9306`
- **Mean Macro F1: `0.8687 ± 0.0789`** | Mean ECE: `0.1593` (Fold 5 is above the 5-fold mean).

### Root Cause of `cat` & `crow` → `rooster` Confusion
- Across all held-out clips, `cat` and `crow` are **negatively correlated** with the `rooster` centroid on average (`-0.2966` and `-0.3086` cosine similarity!).
- **However**, the **7 specific misclassified clips** (`2-110010-A-5`, `2-110011-A-5`, `3-121348-A-9`, `3-124925-A-9`, `4-120160-A-5`, `4-136381-A-9`, `5-177614-A-5`) exhibit **extreme embedding collapse / hubness in centered YAMNet space**: cosine similarity **`0.9323–0.9422`** to the `rooster` centroid and **`0.978–0.9996`** to individual `dog` and `rooster` training clips!
- **Diagnosis:** The issue stems primarily from **pretrained YAMNet embedding similarity / hubness** (short vocalizations/transients clustering near the same direction after mean-pooling & centering), not simply a weak linear boundary.

---

## 2. Image Model — Site-Disjoint Generalisation & Domain Shift

### Species-Level F1 Drop (Leaked Site-Overlapping Split → True Site-Disjoint 5-Fold CV)
| Species | Original (11 Sites Overlap) | Site-Disjoint 5-Fold CV | Drop |
| --- | :---: | :---: | :---: |
| **`raccoon`** | 0.8889 | 0.6829 | **-0.2060** |
| **`empty`** | 1.0000 | 0.8000 | **-0.2000** |
| **`coyote`** | 0.6667 | 0.5116 | **-0.1551** |
| `bobcat` | 0.3333 | 0.3333 | 0.0000 |

- **Per-site variance (`n ≥ 3`):** sites `70`, `76`, and `96` reach **`100%`** accuracy, while sites `43` (`n=6`), `106` (`n=5`), and `33` (`n=5`) collapse to **`33.3%–40.0%`**.
- **Feature normalization (site-disjoint CV):** `zscore_l2` (`0.5841`) ≈ `centered_l2_orig` (`0.5820`) > `l2_only` (`0.5774`) > `zscore_only` (`0.5570`) > `raw_no_norm` (`0.5207`). L2 normalization provides the biggest gain (+6.1 pts).
- **OOD Bootstrap 95% CIs (`n=16` known test / `40` unknown):**
  - Mahalanobis: AUROC `0.7719 [0.6218, 0.8984]`, PR-AUC **`0.8977 [0.8096, 0.9656]`**
  - MSP: AUROC `0.7719 [0.6037, 0.9099]`, PR-AUC `0.8802 [0.7654, 0.9736]`
  - Energy: AUROC `0.7641 [0.6062, 0.9063]`, PR-AUC `0.8652 [0.7377, 0.9705]`
  - Cosine: AUROC `0.7141 [0.5544, 0.8494]`, PR-AUC `0.8700 [0.7679, 0.9502]`
- **Decision:** Keep original `image_model.npz` as baseline; do **not** promote any image candidate until re-trained and evaluated on expanded **site-disjoint** camera-trap data.

---

## 3. Frog Model — Recording-Level, Genus, Shift & LOSO Mahalanobis Validation

> **Important:** `frog_model.npz` consumes **22 pre-extracted ordered UCI Anuran MFCC features only** — no raw-audio frog recognition is claimed.

### Recording-Level Evaluation (`n=8` Independent Held-Out Recordings)
- Both `frog_baseline_v1` (LogReg) and `frog_candidate_v2_svc` (`SVC_rbf_C3_balanced`) achieve **`6/8 (75.0%)`** recording-level species AND genus accuracy (mean-syllable probability pooling per `RecordID`).
- Both fail identically on **RecordID 35** (`HylaMinuta → AdenomeraAndre`) and **RecordID 8** (`AdenomeraAndre → Rhinellagranulosa`).
- **Genus-level syllable macro-F1:** Original LogReg **`0.5413`** (acc `0.6616`) beats `SVC_rbf` **`0.4416`** (acc `0.5848`).

### Session-Level Distribution Shift Explains Failure Directly
| Species | Train n | Test n | Standardized Centroid L2 Shift | Cosine Shift |
| --- | :---: | :---: | :---: | :---: |
| **`AdenomeraAndre`** | 283 | 372 | **7.8947** | **0.6789** |
| **`HylaMinuta`** | 239 | 39 | **5.7331** | **0.5350** |
| `Ameeregatrivittata` | 321 | 163 | 4.1901 | 0.3460 |
| `AdenomeraHylaedactylus` | 2733 | 437 | 3.8244 | 0.4648 |
| `LeptodactylusFuscus` | 43 | 205 | 2.4053 | 0.0695 |
| `Rhinellagranulosa` | 65 | 1 | 2.0464 | 0.1128 |
| `HypsiboasCinerascens` | 404 | 10 | 2.0065 | 0.0507 |
| `HypsiboasCordobae` | 692 | 100 | 0.8215 | 0.0390 |

### Independent Leave-One-Species-Out (LOSO) Validation of Mahalanobis OOD
Validated purely on the 8 known species (**zero peeking** at `OsteocephalusOophagus` or `ScinaxRuber`):
- **Mean Mahalanobis AUROC: `0.8913`** vs. **Mean Cosine AUROC: `0.8465`** (+0.0448, winning **6/8** held-out species).
- **Held-out Unknown Split (`262` vs `1,327`) with non-overlapping 95% bootstrap CIs:**
  - **Mahalanobis**: AUROC **`0.7479 [0.7172, 0.7793]`**, PR-AUC **`0.4181 [0.3598, 0.4835]`**
  - Original MSP: AUROC `0.6727 [0.6456, 0.7012]`, PR-AUC `0.2124 [0.1886, 0.2432]`
- **Decision:** Keep original `frog_model.npz` as baseline classifier; **Ledoit-Wolf Mahalanobis distance is statistically validated** as the superior open-set novelty scorer for frog MFCC features.

---

## 4. Promotion Summary
- **Active baselines preserved unchanged:** `audio_model.npz`, `image_model.npz`, `frog_model.npz`.
- **Candidates NOT promoted:** `audio_model_candidate_v2.npz` (raw-scale floor vs. `T=0.5743` mismatch), `image_model_candidate_v2.npz` (degenerate threshold on small `val`), `frog_candidate_v2.joblib` (worse genus-level & held-out F1 than baseline).
- **Validated framework upgrades ready in `backend/ai/`:** Modular `OpenSetConfig`/`LinearOpenSetModel`/`MahalanobisScorer`, `ModelLab`, and genuine explainability engines (`23/23` tests passing).
