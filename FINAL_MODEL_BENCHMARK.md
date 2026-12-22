# EchoTrace — Final Model Benchmark (Phases 1–4)

All metrics computed read-only from cached artifacts on identical held-out splits. **External field-data evaluation has NOT been performed.**

## 1. Closed-Set Classification Benchmarks
| Modality | Validation Tier | Accuracy | Macro-F1 | ECE | Note |
| --- | --- | :---: | :---: | :---: | --- |
| Audio (YAMNet) | Held-out Fold 5 (`n=32`) | 0.9375 | 0.9306 | 0.2036 | Active baseline |
| Audio (YAMNet) | Outer 5-fold CV (`n=160`) | — | 0.8687 ± 0.0789 | 0.1593 | More realistic estimate |
| Audio noise pre-gate | Held-out Fold 5 (`n=32`) | **0.9688** | **0.9697** | — | Only `1/40` unknown fauna suppressed |
| Image (DINOv2) | Original split (11 shared sites) | 0.7500 | 0.7222 | 0.2778 | Site-overlap optimistic |
| Image (DINOv2) | **Site-disjoint 5-fold CV (`n=80`)** | **0.5875** | **0.5820** | — | Honest unseen-site estimate |
| Frog (22 MFCCs only) | Held-out syllables (`n=1327`) | 0.6586 | 0.4944 | 0.1678 | `AdenomeraAndre` `0/372` (shift L2=7.89) |
| Frog (22 MFCCs only) | Recording-level (`n=8` recs) | **0.7500 (6/8)** | — | — | Independent session unit |
| Reasoning priority (synth) | 5-fold Stratified CV (`n=108`) | 0.8889 | 0.8586 | — | Local baseline (NOT Adaption-trained) |

## 2. Open-Set Unknown-Species Detection Benchmarks (Phase 4 Hybrid Z-Score Upgrade)
| Modality | MSP AUROC / PR-AUC | Mahalanobis AUROC / PR-AUC | **Hybrid Z-Score AUROC / PR-AUC** | Hybrid `q90_val` TPR / FPR |
| --- | :---: | :---: | :---: | :---: |
| **Audio** | 0.9531 / 0.9384 | 0.7508 / 0.8521 | 0.9273 / **`0.9530`** | **82.5%** / 12.5% |
| **Image** | 0.7719 / 0.8802 | 0.7719 / 0.8977 | **`0.8406`** / **`0.9393`** | 7.5% / 0.0% |
| **Frog** | 0.6727 / 0.2124 | **`0.8868`** / **`0.7525`** | 0.8423 / 0.5640 | 72.9% / 26.4% |

*(Note: frog Mahalanobis here runs on L2-normalized standardized features matching `backend/ai/openset.py`, raising PR-AUC from `0.2124` → **`0.7525`** and AUROC from `0.6727` → **`0.8868`**!)*

## 3. Original Model Integrity
All original `.npz` and `.onnx` files remain untouched and SHA-256 verified. Automated test suite: **`31 / 31` passed**.
