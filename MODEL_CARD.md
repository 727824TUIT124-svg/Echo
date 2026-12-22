# EchoTrace Model Card (Updated — Phase 3)

## Overview
EchoTrace ships three exploratory baseline open-set classifiers built with class-balanced L2-normalized logistic regression (`C=10`, `class_weight='balanced'`). None of the bundled models have undergone **external field-data evaluation**, and none establish confirmed new species discovery.

## Active Baseline Models (Untouched Originals)

### 1. Audio Classifier (`audio_model.npz`)
- **Encoder**: Google YAMNet ONNX (`yam.onnx`, 1024-dim mean-pooled embeddings, 16 kHz mono, 5 s windows capped at 300 s).
- **Known Classes (8)**: `cow`, `dog`, `engine`, `frog`, `rain`, `rooster`, `thunderstorm`, `wind`. Withheld: `cat`, `crow`.
- **Internal Outer 5-Fold CV (`n=160`)**: Macro-F1 **`0.8687 ± 0.0789`**, mean ECE `0.1593`.
- **Held-Out Fold 5 (`n=32/40`)**: Closed macro-F1 `0.9306`, accuracy `0.9375`, ECE `0.2036`, MSP AUROC `0.9531 [0.8847, 1.0]`, PR-AUC `0.9384 [0.8392, 1.0]`, unknown TPR `72.5%` (29/40 floor-only) / `75.0%` (30/40 any-review), known FPR `6.25%` (floor) / `12.5%` (any-review).
- **Key Failure Mode**: 7/10 missed unknowns (`cat`/`crow`) collapse onto `rooster` in centered YAMNet space (`0.932–0.942` cosine similarity to `rooster`, `0.978–0.9996` to individual `dog`/`rooster` train clips).

### 2. Image Classifier (`image_model.npz`)
- **Encoder**: Meta DINOv2 Small ONNX (`dino.onnx`, 384-dim CLS embeddings, EXIF-transposed RGB, 224×224 bicubic, ImageNet norm).
- **Known Classes (4)**: `bobcat`, `coyote`, `empty`, `raccoon`. Proxy val: `rabbit`, `squirrel`. Withheld: `opossum`, `skunk`.
- **Original Split (11 overlapping sites!)**: Closed macro-F1 `0.7222`, accuracy `0.7500`, ECE `0.2778`, proxy-floor unknown TPR `95.0%` (38/40), known FPR **`62.5%` (10/16)**.
- **True Site-Disjoint 5-Fold CV (`n=80`)**: Closed macro-F1 drops to **`0.5820`** (accuracy `0.5875`). Largest drops: `raccoon` (`-0.2060`), `empty` (`-0.2000`), `coyote` (`-0.1551`).
- **OOD Bootstrap 95% CIs**: Mahalanobis AUROC `0.7719 [0.6218, 0.8984]` / PR-AUC **`0.8977 [0.8096, 0.9656]`** vs. MSP PR-AUC `0.8802`.
- **Explainability**: Verified DINOv2 4×4 patch occlusion (`r = 0.9937` horizontal-flip consistency on sample bobcat frame).

### 3. Frog Feature Classifier (`frog_model.npz` — Tabular MFCC Only)
- **Input**: **22 pre-extracted ordered UCI Anuran MFCC numeric features only.** Does **not** classify raw audio.
- **Known Classes (8)**: `AdenomeraAndre`, `AdenomeraHylaedactylus`, `Ameeregatrivittata`, `HylaMinuta`, `HypsiboasCinerascens`, `HypsiboasCordobae`, `LeptodactylusFuscus`, `Rhinellagranulosa`. Withheld: `OsteocephalusOophagus`, `ScinaxRuber`.
- **Recording-Level Held-Out (`n=8` independent recordings)**: `6/8 (75.0%)` species & genus accuracy.
- **Syllable-Level Held-Out (`n=1327/262`)**: Closed macro-F1 **`0.4944`**, genus macro-F1 `0.5413`, accuracy `0.6586`, ECE `0.1678`, MSP AUROC `0.6727 [0.6456, 0.7012]`, PR-AUC `0.2124 [0.1886, 0.2432]`.
- **Key Failure Mode**: Extreme session-level distribution shift — `AdenomeraAndre` test recording shifted L2=`7.89` (cosine `0.679`) and scored `0/372`.
- **Validated Open-Set Upgrade**: Ledoit-Wolf Mahalanobis distance achieved **`0.8913` mean LOSO AUROC** (vs. `0.8465` cosine) and **`0.7479 [0.7172, 0.7793]`** held-out AUROC with **`0.4181 [0.3598, 0.4835]` PR-AUC (≈2× MSP)**.

## Phase 4 Additions (Mission 02: Beyond The Canopy)
- **Hybrid Z-Score OOD (MSP + Ledoit-Wolf Mahalanobis):** Image AUROC **`0.8406`** / PR-AUC **`0.9393`**; Audio PR-AUC **`0.9530`**; Frog Mahalanobis (L2-standardized) AUROC **`0.8868`** / PR-AUC **`0.7525`**.
- **Two-Stage Acoustic Noise Pre-Gate:** `96.88%` accuracy, `1.0000` AUROC on ESC-50 fold 5; `1/40` unknown fauna falsely suppressed.
- **Clustering (`HDBSCAN_min2`):** Audio eval purity **`0.9750`** (vs. `0.3393` DBSCAN); Image unknown-only purity **`1.0000`** with `25%` noise (vs. `40%` DBSCAN).
- **Adaption AI SDK (`adaption 0.21.0`):** Integrated in `backend/integrations/adaption/` (dataset optimizer + 108 validated synthetic reasoning records + AutoScientist launcher). Live cloud training requires `ADAPTION_API_KEY` (`cloud_executed: false` in this session).
- **No external field data** and **no paired real wildlife audio+image benchmark** are bundled.

## Attribution
- ESC-50 (Karol J. Piczak, CC BY-NC) · UCI Anuran Calls MFCCs (Juan G. Colonna et al., CC BY 4.0) · Caltech Camera Traps (Beery, Van Horn & Perona, CDLA Permissive) · YAMNet ONNX & DINOv2 Small ONNX.

