# EchoTrace — Data Leakage Audit

Audit date: 2026-12-22

## 1. Split & Group Integrity Matrix
| Modality | Primary Group Key | Crossing Splits | Duplicate Embeddings (5 dp) | Unknown Classes in Train? | Secondary Leakage |
| --- | --- | :---: | :---: | :---: | --- |
| **Audio** (`200`) | `src_file` + ESC-50 fold | **0** | **0** | **No** | Clean (`train`: 1–3, `val`: 4, `test`: 5). |
| **Image** (`160`) | `seq_id` | **0** | **0** | **No** | **HIGH: 11/50 camera `site`s overlap `train` ↔ `val`/`test`** (60 pairs; **0 within 24 h**, **0 within 1 h**). Background memorization inflates closed F1 from `0.5820` (site-disjoint) to `0.7222` (original). |
| **Frog** (`7,195`) | `RecordID` | **0** | **0** | **No** | Only **1 `RecordID` per species** in `test` (severe session-shift variance, not train→test leakage). |

## 2. Preprocessing, Fitting & Calibration Boundaries
- **Standardization / centering (`center`, `scale`)**: Verified fitted strictly on `train` only across `train.py`, `run_phase2.py`, `run_phase3.py`, and `run_phase4_science.py`.
- **`MahalanobisScorer`**: Fitted strictly on `train` (or `fit_m` inside LOSO / CV folds). Never sees `test` or `unknown`.
- **PCA whitening (`adapt_embeddings_unsupervised`)**: Fitted strictly on `train+val` (`dev_mask`), never on `test` or `unknown`.
- **Threshold calibration**:
  - `audio` / `frog` `floor`, `threshold`, `margin`: Quantiles computed exclusively on `val` (`q10`, `q90`, `q05`).
  - `image` `floor`: Youden-J maximized on `val` + `proxy` (`rabbit`, `squirrel`), never on `test` or `unknown` (`opossum`, `skunk`).
  - **Caveat noted in `README.md`:** Comparing multiple threshold *strategies* (`q05`/`q10`/`q20`/proxy) after inspecting results introduces mild meta-selection risk; any final threshold must be frozen and evaluated on fresh independent data.
- **Synthetic Adaption dataset (`echotrace_synthetic_reasoning.jsonl`)**: Zero rows derived from held-out `test` or `unknown` records (`derived_from_held_out_test: false` verified on all 108 rows).

## 3. Recommended Remediation
- Re-split Caltech Camera Traps strictly with `GroupKFold(groups=site)` and expand `val` count beyond 4 images/class before promoting any image candidate.
- Collect multiple independent `RecordID`s per frog species in `test` before comparing classifier families.
