# EchoTrace Model Evaluation Report

Generated from read-only reproduction against original `*_features.npz`, `*_model.npz`, and `*_metrics.json` artifacts on 2026-12-22. **No original model files were overwritten.**

## 1. Exact Reproduction & Data Leakage Audit
All three models reproduced saved `closed_macro_f1` and `confidence_auroc` values exactly (`f1_diff = 0.0`).

| Task | Exact Match | Groups Crossing Splits | Held-Out Overlap w/ Train | Train | Val | Proxy | Test Known | Test Unfamiliar |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Audio | Yes | 0 | None | 96 | 32 | 0 | 32 | 40 |
| Image | Yes | 0 | None | 48 | 16 | 40 | 16 | 40 |
| Frog | Yes | 0 | None | 4780 | 826 | 0 | 1327 | 262 |

## 2. Classification & Open-Set Performance

| Task | Closed Acc | Macro Prec | Macro Rec | Macro F1 | Conf AUROC | Conf PR-AUC | Dist AUROC | Dist PR-AUC | Any-Review Unknown TPR | Any-Review Known FPR |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Audio | 0.9375 | 0.9500 | 0.9375 | 0.9306 | 0.9531 | 0.9384 | 0.7797 | 0.8091 | 0.7500 (30/40) | 0.1250 (4/32) |
| Image | 0.7500 | 0.7250 | 0.7500 | 0.7222 | 0.7719 | 0.8802 | 0.7141 | 0.8700 | 0.9500 (38/40) | 0.6250 (10/16) |
| Frog | 0.6586 | 0.4752 | 0.7279 | 0.4944 | 0.6727 | 0.2124 | 0.5666 | 0.2025 | 0.6870 (180/262) | 0.6300 (836/1327) |

## 3. Confusion Matrix Highlights (Held-Out Known Test Set)
- **Audio** (order: `cow, dog, engine, frog, rain, rooster, thunderstorm, wind`): 30/32 correct. Only errors were 2 `frog` clips predicted as `thunderstorm` (1) and `wind` (1).
- **Image** (order: `bobcat, coyote, empty, raccoon`): 12/16 correct. `empty` (4/4) and `raccoon` (4/4) were perfect; `bobcat` had 1/4 correct (2→`coyote`, 1→`raccoon`) and `coyote` had 3/4 correct (1→`bobcat`).
- **Frog** (order: `AdenomeraAndre, AdenomeraHylaedactylus, Ameeregatrivittata, HylaMinuta, HypsiboasCinerascens, HypsiboasCordobae, LeptodactylusFuscus, Rhinellagranulosa`): Heavily imbalanced held-out recording groups. `AdenomeraAndre` scored **0/372** (224→`Rhinellagranulosa`, 79→`HypsiboasCinerascens`, 43→`LeptodactylusFuscus`, 19→`HylaMinuta`, 7→`HypsiboasCordobae`), while `Rhinellagranulosa` had only 1 test sample (1/1).

## 4. Calibration Threshold Comparison (Read-Only Analysis)
Comparing validation-quantile confidence floors (`q05`, `q10`, `q20`) against each model's saved floor (confidence floor rule alone, excluding distance/margin):

| Task | Strategy | Floor | Unknown TPR | Known FPR | TP | FP | FN | TN | Youden J |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Audio | `q05_val_floor` | 0.4012 | 0.6500 | 0.0625 | 26 | 2 | 14 | 30 | 0.5875 |
| Audio | **`saved_floor` (`q10`)** | 0.4340 | 0.7250 | 0.0625 | 29 | 2 | 11 | 30 | 0.6625 |
| Audio | `q20_val_floor` | 0.5270 | 1.0000 | 0.0938 | 40 | 3 | 0 | 29 | 0.9062 |
| Image | `q05_val_floor` | 0.3262 | 0.0000 | 0.0000 | 0 | 0 | 40 | 16 | 0.0000 |
| Image | `q10_val_floor` | 0.3467 | 0.0000 | 0.0000 | 0 | 0 | 40 | 16 | 0.0000 |
| Image | `q20_val_floor` | 0.4010 | 0.1250 | 0.0000 | 5 | 0 | 35 | 16 | 0.1250 |
| Image | **`saved_floor` (proxy)** | 0.7094 | 0.9500 | 0.6250 | 38 | 10 | 2 | 6 | 0.3250 |
| Frog | `q05_val_floor` | 0.5727 | 0.2176 | 0.2148 | 57 | 285 | 205 | 1042 | 0.0028 |
| Frog | **`saved_floor` (`q10`)** | 0.6558 | 0.3053 | 0.2622 | 80 | 348 | 182 | 979 | 0.0431 |
| Frog | `q20_val_floor` | 0.7923 | 0.5458 | 0.3233 | 143 | 429 | 119 | 898 | 0.2225 |

## 5. Key Trade-Offs & Recommendations
1. **Original models were preserved untouched.** Although `q20` looked strong on Audio's 32/40 test split, sample sizes are far too small to justify overwriting `audio_model.npz` without fresh held-out field data.
2. **Image threshold trade-off:** The high `0.7094` floor prioritizes catching unfamiliar species (`38/40`) at the cost of flagging `62.5%` of known frames for review. Collecting more site-disjoint training/validation images is the real fix.
3. **Frog model weakness:** Low precision/F1 (`0.4944`) and poor PR-AUC (`0.2124`) indicate weak open-set separability across recording sessions. Do not deploy frog predictions for automated biodiversity claims.
