# EchoTrace — Explainable AI Report

Implemented in [backend/ai/explainability.py](backend/ai/explainability.py). Every explanation is computed directly from genuine model forward passes or exact mathematical weights — zero decorative heatmaps.

## 1. Image Explainability (`explain_image_occlusion`)
- **Method:** Spatial **4×4 patch-occlusion sensitivity** over the actual DINOv2 Small ONNX encoder + linear head. Each patch is replaced with the ImageNet normalized mean (`0.0`), measuring the exact drop in predicted-class probability.
- **Measured Result on `camera-trap-bobcat.jpg`:**
  - Predicted class: `bobcat` (baseline confidence `0.3524`)
  - Single most influential patch: **`(row=2, col=2)`** (center-lower subject area)
  - Max probability drop when occluded: **`0.1511`** (confidence drops from `0.3524` → `0.2013`)
- **Consistency Verification (Horizontal Flip Test):**
  - Mirroring the input image horizontally and correlating the mirrored 4×4 occlusion heatmap against the original produced **Pearson `r = 0.9937`**, confirming strong spatial consistency.
- **Plot:** [experiments/plots/phase3_image_site_and_occlusion.png](experiments/plots/phase3_image_site_and_occlusion.png) (right panel).

## 2. Audio Explainability (`explain_audio_segments`)
- **Method:** Combines per-window model confidence trajectories (`confidence_min`, `confidence_max`, `confidence_std`), review flags, cosine distance, and **real FFT spectral band energy ratios** (`<500 Hz`, `500–2500 Hz`, `>2500 Hz`, peak Hz) for each 5-second window.
- **Unit Verification:** A synthetic 1,000 Hz sine wave concentrates >90% of measured spectral energy in `mid_500_2500hz`, matching physics directly.

## 3. Frog Tabular Explainability (`explain_frog_prediction`)
- **Method:** **Exact additive linear log-odds attribution**: `contribution[i] = x_norm[i] * W[pred_class, i]` across all 22 standardized UCI MFCC features, plus runner-up class, margin, cosine distance, and explicit boolean uncertainty drivers (`below_confidence_floor`, `above_distance_threshold`, `narrow_margin`).
- **Mathematical Exactness Test:** Automated test verifies `sum(log_odds_contribution) + b[cls] == logit[cls]` to 3 decimal places.
- **Sample Output (first test row, `Rhinellagranulosa`):** strongest drivers were `MFCC_7` (`+2.7242`), `MFCC_9` (`+1.8939`), `MFCC_8` (`+1.4606`), `MFCC_5` (`+1.2096`), and `MFCC_20` (`+1.0459`).
