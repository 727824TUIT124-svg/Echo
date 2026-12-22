# EchoTrace — Acoustic Intelligence Report

Implementation: [backend/ai/acoustic.py](backend/ai/acoustic.py)  
Results: [experiments/phase4_science_results.json](experiments/phase4_science_results.json)

## 1. Two-Stage Environmental-Noise vs. Biological-Fauna Pre-Gate
Trained on ESC-50 folds 1–3 (`train`), calibrated on fold 4 (`val`), evaluated on fold 5 (`test`: 16 fauna vs 16 noise) + 40 held-out `cat`/`crow` biological clips:
- **Held-out known accuracy:** **`0.9688`** (31/32)
- **Held-out known F1:** **`0.9697`**
- **Held-out AUROC:** **`1.0000`**
- **Unknown fauna falsely suppressed as noise:** **`1 / 40` (`2.5%`)**

## 2. Diagnostic Embedding Perturbation Robustness
Gaussian noise added to L2-normalized test YAMNet embeddings (diagnostic sensitivity check — *not* raw waveform augmentation):
- `σ = 0.00`: Macro-F1 **`0.9306`**
- `σ = 0.01`: Macro-F1 **`0.9306`**
- `σ = 0.03`: Macro-F1 **`0.9306`**
- `σ = 0.05`: Macro-F1 **`0.8544`**

## 3. Signal Quality Diagnostics (Controlled Waveforms)
| Test Signal | RMS | Peak | ZCR | Centroid (Hz) | Flatness | Quality Flag |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| Pure 1 kHz tone | 0.2121 | 0.3000 | 0.1250 | 1000.0 | 0.0000 | `acceptable` |
| Broadband white noise | 0.1503 | 0.6068 | 0.5035 | 4013.6 | 0.5626 | `noisy_broadband` |
| Near-silent | 0.0000 | 0.0000 | 0.0000 | 4000.0 | 1.0000 | `near_silent` |

## 4. Scope Honesty
- Overlapping-call source separation and multi-individual animal counting are **not** implemented or claimed.
- Segment-level temporal consistency is implemented in `evaluate_temporal_consistency()`.
