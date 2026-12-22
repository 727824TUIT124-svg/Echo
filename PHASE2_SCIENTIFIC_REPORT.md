# EchoTrace — Phase 2 Scientific Model Evaluation & Improvement Report

Date: 2026-12-22  
Reproducible script: [experiments/run_phase2.py](experiments/run_phase2.py)  
Raw results JSON: [experiments/phase2_results.json](experiments/phase2_results.json)  
Plots: [experiments/plots/calibration_curves.png](experiments/plots/calibration_curves.png), [experiments/plots/ood_roc_comparison.png](experiments/plots/ood_roc_comparison.png)

> **Integrity Guarantee:** All original model files (`audio_model.npz`, `image_model.npz`, `frog_model.npz`) and datasets remain **untouched** (SHA-256 verified). Experimental candidates are saved separately under `experiments/candidates/`. **No model is promoted automatically without independent held-out field data.**

---

## 1. Evaluation Taxonomy (Internal vs. Held-Out vs. External Field)
| Tier | What It Measures | EchoTrace Status |
| --- | --- | --- |
| **Internal CV** | Group-aware cross-validation on `train+val` (or 80 known images by `site`) | **Completed** (`GroupKFold` by ESC fold, camera `site`, and frog `RecordID`) |
| **Held-Out Evaluation** | Frozen evaluation against original withheld `test` and `unknown` splits | **Completed** (reproduced exactly; `f1_diff = 0.0`) |
| **External Field-Data Evaluation** | Unseen real-world habitats, microphones, camera sites, species, overlapping calls | **NOT performed** — no field test data bundled. Do not claim field-ready accuracy. |

---

## 2. Data Leakage Audit Findings
| Dataset | Primary Group Key | Crossing Splits | Secondary/Hidden Leakage | Impact |
| --- | --- | :---: | --- | --- |
| **Audio (ESC-50)** | `src_file` + ESC fold | **0** | None detected (`train`: folds 1–3, `val`: 4, `test`: 5). | Small split (`32` known test, `40` unknown). |
| **Image (Caltech)** | `seq_id` | **0** | **11 of 50 camera sites cross between `train` and `val`/`test`** (`112, 114, 125, 130, 33, 43, 46, 57, 70, 76, 96`). | **Major:** closed-set F1 drops from **`0.7222` → `0.5820`** under true site-disjoint 5-fold CV (-14.0 pts)! |
| **Frog (UCI Anuran)** | `RecordID` | **0** | Every known species has only **1 `RecordID`** in `test` (e.g., `AdenomeraAndre`: 372 rows from 1 recording; `Rhinellagranulosa`: 1 row). | Extreme session-level domain shift & class imbalance. |

---

## 3. Image Model (`image_model.npz`) — Reducing 62.5% Known-Class FPR
### Original Held-Out Baseline
- Closed macro-F1: `0.7222` | Accuracy: `0.7500` | ECE: `0.2778` | NLL: `0.6390`
- Confusion matrix (`bobcat, coyote, empty, raccoon`): `bobcat` 1/4 (`2→coyote`, `1→raccoon`), `coyote` 3/4 (`1→bobcat`), `empty` 4/4, `raccoon` 4/4.
- Original proxy floor (`0.7094`): Unknown TPR **`95.0%` (38/40)**, Known FPR **`62.5%` (10/16)**.

### Calibration & OOD Scorer Comparison
| Strategy | AUROC | PR-AUC | Unknown TPR | Known FPR | Notes |
| --- | :---: | :---: | :---: | :---: | --- |
| Original MSP (`floor=0.7094`) | 0.7719 | 0.8802 | 0.9500 (38/40) | **0.6250 (10/16)** | Rejects most known fauna |
| Temperature scaling (`T=0.9548`, val) | — | — | — | — | Marginal ECE `0.2778 → 0.2705`, NLL `0.6390 → 0.6276` |
| MSP (`FPR ≤ 20%` cap on cal) | 0.7719 | 0.8802 | 0.0000 (0/40) | 0.0000 (0/16) | Proxy/val overlap prevents sharp cut |
| Energy (`FPR ≤ 20%` cap on cal) | 0.7641 | 0.8652 | 0.0000 (0/40) | 0.0000 (0/16) | Worse PR-AUC than MSP |
| Cosine centroid (`q90_val`) | 0.7141 | 0.8700 | 0.0500 (2/40) | 0.0000 (0/16) | Very conservative |
| **Ledoit-Wolf Mahalanobis (`FPR ≤ 20%` cap)** | **0.7719** | **0.8977** | **0.2750 (11/40)** | **0.0000 (0/16)** | Best low-FPR precision |
| **Class-specific `q10_val` floors** | — | — | **0.3250 (13/40)** | **0.0625 (1/16)** | High variance (`n=4` val/class) |

### True Site-Disjoint 5-Fold CV (`n=80` known images across 50 sites)
| Model | Site-Disjoint Macro-F1 | Site-Disjoint Accuracy |
| --- | :---: | :---: |
| **`LogReg_C10_orig_like`** | **0.5820** | **0.5875** |
| `LogReg_C2_l2` | 0.5601 | 0.5750 |
| `LDA_shrinkage` | 0.5594 | 0.5500 |
| `LogReg_C1` | 0.5534 | 0.5750 |
| `SVC_linear_C1` | 0.5341 | 0.5375 |
| `SVC_rbf_C2` | 0.4702 | 0.4500 |

**Promotion Decision:** **Do NOT promote `image_model_candidate_v2.npz`.** Although `C=5.0` nudged AUROC to `0.7859`, the capped proxy threshold degenerated to `Infinity` (`0%` TPR) due to tiny sample count (`n=16` val) and camera-site overlap. Real improvement requires site-disjoint camera-trap data expansion.

---

## 4. Frog Model (`frog_model.npz` — 22 Tabular MFCC Features Only)
> **Capability Reminder:** The frog model operates strictly on 22 pre-extracted ordered UCI Anuran MFCC features. Raw audio frog recognition is **not** claimed or implemented.

### Internal `RecordID`-Grouped 5-Fold CV (`train+val`, 5,606 rows)
| Model | Scaling / Weighting | Group-CV Macro-F1 | Group-CV Acc |
| --- | --- | :---: | :---: |
| Original LogReg (`C=10`) | Standard + L2, balanced | 0.6647 | 0.8742 |
| LogReg (`C=1`) | Standard, unweighted | 0.6847 | 0.8892 |
| LogReg (`C=1`) | PowerTransformer, unweighted | 0.6836 | 0.8896 |
| LogReg (`C=1`) | RobustScaler, unweighted | 0.6730 | 0.8874 |
| `RandomForest_200` | Unweighted | 0.6861 | 0.8917 |
| `KNN_7_distance` | Standard | 0.6961 | 0.8894 |
| `ExtraTrees_200` | Balanced | 0.7033 | **0.8967** |
| **`SVC_rbf_C3`** | **Standard, balanced** | **0.7049** | 0.8874 |

### Held-Out Single-Recording Test Split (`test`: 1,327 rows, `unknown`: 262 rows)
| Model | Held-Out Macro-F1 | Held-Out Acc | ECE | Conf AUROC | Conf PR-AUC |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Original LogReg (`C=10`)** | 0.4944 | **0.6586** | 0.1678 | 0.6727 | 0.2124 |
| `SVC_rbf_C3_balanced` *(saved candidate)* | 0.4244 | 0.5750 | 0.1850 | **0.6845** | 0.2265 |
| `ExtraTrees_200_balanced` | 0.4243 | 0.5968 | 0.0620 | 0.6572 | 0.2042 |
| `ExtraTrees_200_unweighted` | **0.5025** | 0.5772 | **0.0577** | 0.5906 | 0.1741 |

### Open-Set Unknown Detection Breakthrough (Mahalanobis Distance)
| Scorer | AUROC | PR-AUC | Unknown TPR | Known FPR |
| --- | :---: | :---: | :---: | :---: |
| Original MSP (`q10_val`) | 0.6727 | 0.2124 | 0.3053 (80/262) | 0.2622 (348/1327) |
| **Ledoit-Wolf Mahalanobis (`q90_val=7.3745`)** | **0.7479** | **0.4181 (≈2×)** | **0.6069 (159/262)** | **0.2434 (323/1327)** |

- **Top MFCC features (val permutation importance):** indices `9` (`0.1942`), `19` (`0.1681`), `2` (`0.1629`), `3` (`0.1098`), `20` (`0.0935`), `7` (`0.0813`), `8` (`0.0675`), `21` (`0.0580`).
- **Root failure:** Across **every** model tested, `AdenomeraAndre` scored **0/372** on the held-out single recording — confirming session-level acoustic shift rather than mere classifier choice.
- **Promotion Decision:** **Keep original `frog_model.npz` as active baseline.** Candidate `experiments/candidates/frog_candidate_v2.joblib` (`SVC_rbf_C3_balanced`) won GroupKFold CV (`0.7049`) but regressed on the single-recording held-out split (`0.4244`). Mahalanobis OOD scoring is the clearest validated open-set upgrade candidate for future integration.

---

## 5. Audio Model (`audio_model.npz`) — Investigating the 25% Unknown Miss Rate
### Original Baseline & Error Analysis
- Closed macro-F1: `0.9306` | Accuracy: `0.9375` | Raw ECE: `0.2036`
- **Temperature scaling (`T=0.5743` fit on `val` only):** ECE drops **60% (`0.2036` → `0.0817`)**!
- **All 10 missed unknowns (`cat` / `crow`):**
  - **7 of 10** were misclassified as **`rooster`** with tight cosine distances (`0.0578–0.0677`): `2-110010-A-5.wav`, `2-110011-A-5.wav`, `3-121348-A-9.wav`, `3-124925-A-9.wav`, `4-120160-A-5.wav`, `4-136381-A-9.wav`, `5-177614-A-5.wav`.
  - Remaining 3: `2-108767-B-9.wav` (`crow→wind`), `4-138344-A-9.wav` (`crow→frog`), `5-172299-A-5.wav` (`cat→dog`).

### OOD Threshold & Scorer Sweep (Calibrated on `val` Quantiles Only)
| Scorer & Quantile | AUROC | PR-AUC | Unknown TPR | Known FPR | TP / FP / FN / TN |
| --- | :---: | :---: | :---: | :---: | :---: |
| MSP `q90_val` (original `floor=0.4340`) | **0.9531** | **0.9384** | 0.7250 | 0.0625 | 29 / 2 / 11 / 30 |
| MSP `q85_val` (`floor=0.4709`) | **0.9531** | **0.9384** | **0.8500** | 0.0938 | 34 / 3 / 6 / 29 |
| **MSP `q80_val` (`floor=0.5270`)** | **0.9531** | **0.9384** | **1.0000** | **0.0938** | **40 / 3 / 0 / 29** |
| Energy `q90_val` (`-2.8838`) | 0.8805 | 0.9011 | 0.8250 | 0.1250 | 33 / 4 / 7 / 28 |
| Cosine distance `q90_val` | 0.7797 | 0.8091 | 0.3500 | 0.0625 | 14 / 2 / 26 / 30 |
| Mahalanobis `q90_val` | 0.7508 | 0.8521 | 0.5500 | 0.0625 | 22 / 2 / 18 / 30 |

### ESC-50 4-Fold CV (`C` Sweep on `train+val`, 128 clips)
- `C=1.0`: `0.8308` F1 | `C=3.0`: `0.8546` F1 | `C=10.0`: `0.8705` F1 | `C=25.0`: `0.8846` F1.

### Candidate Saved & Promotion Decision
- Saved separately as [experiments/candidates/audio_model_candidate_v2.npz](experiments/candidates/audio_model_candidate_v2.npz) (`T=0.5743`, `q20_floor=0.5270`).
- **Recommendation:** Keep original `audio_model.npz` as default until validated on larger multi-habitat field audio. Raising the review floor toward `q15`–`q20` is a strong, tunable operating point when minimizing missed unfamiliar calls is prioritized over ~3% extra review load.

---

## 6. Calibration & ROC Visualizations
Generated directly from held-out predictions:
- [experiments/plots/calibration_curves.png](experiments/plots/calibration_curves.png) — reliability curves comparing original vs. temperature-scaled / candidate models.
- [experiments/plots/ood_roc_comparison.png](experiments/plots/ood_roc_comparison.png) — unknown-detection ROC curves across MSP, Energy, Cosine, and Ledoit-Wolf Mahalanobis scorers.

---

## 7. Next Steps Required Before Any Field Deployment
1. **Image**: Re-split Caltech Camera Traps strictly **by `site`** and expand training/validation diversity (current `n=4` val/class is statistically fragile).
2. **Frog**: Collect multi-recording held-out test sessions per species (especially `AdenomeraAndre` and `Rhinellagranulosa`), adopt Mahalanobis distance for open-set screening, and retain tabular-only labeling.
3. **Audio**: Test `audio_model_candidate_v2.npz` (`T=0.5743`, `q20_floor=0.5270`) on independent field recordings with rain/wind interference and overlapping calls, and pair with segment-consistency aggregation already built into `backend/services/inference.py`.
