# EchoTrace — Independent Metric Reproducibility Report

Independently recomputed from raw `.npz` and `.csv` files on 2026-12-22.

## 1. Phase 1 Saved Metrics JSON Parity
| Task | `closed_macro_f1` Diff | `confidence_auroc` Diff | `distance_auroc` Diff | Exact Match |
| --- | :---: | :---: | :---: | :---: |
| `audio` | `0.00e+00` | `0.00e+00` | `0.00e+00` | YES |
| `image` | `0.00e+00` | `0.00e+00` | `0.00e+00` | YES |
| `frog` | `0.00e+00` | `0.00e+00` | `0.00e+00` | YES |

## 2. Reconciled Phase 3 vs. Phase 4 Frog Mahalanobis Discrepancy
| Script / Preprocessing | AUROC | PR-AUC | Explanation |
| --- | :---: | :---: | --- |
| Phase 3 (`StandardScaler` **unnormalized**) | `0.7479` | `0.4181` | Retains radial volume/energy shift across sessions |
| Phase 4 (**L2-normalized** `(X - center) / scale`) | **`0.8868`** | **`0.7525`** | Matches `LinearOpenSetModel.transform` — projects out radial recording shift! |

Both figures are mathematically reproducible; the preprocessing difference (`L2` vs non-`L2`) accounts for the entire `+0.1389` AUROC and `+0.3344` PR-AUC gain.

## 3. Reconciled Audio Candidate v2 Temperature/Threshold Bug
- `audio_model_candidate_v2.npz` stored raw `T=1.0` `q20` floor (`0.5270`) alongside `T=0.5743`:
  - **As saved (mismatched):** Unknown TPR = `0.5000 (20/40)`, Known FPR = `0.0312 (1/32)`.
  - **Properly recomputed `T=0.5743`-scaled `q20` floor (`0.7703`):** Unknown TPR = **`0.9750 (39/40)`**, Known FPR = **`0.0938 (3/32)`**.

## 4. Clustering Audit — Purity Inflation Check (ARI, NMI, Size Distribution)
| Dataset (`n`, true classes) | Algorithm | Clusters `k` | Noise `-1` | Size-2 Pairs | Largest Sizes | Purity | **ARI** | **NMI** |
| --- | --- | :---: | :---: | :---: | --- | :---: | :---: | :---: |
| Audio eval (`72`, `10`) | `DBSCAN_0.45` | 2 | 1 | 0 | `[61, 10]` | 0.339 | -0.005 | 0.151 |
| Audio eval (`72`, `10`) | `HDBSCAN_min2` | 18 | 6 | **8** | `[17, 5, 4, 4, 4, 4, 3, 3]` | **0.975** *(inflated)* | 0.541 | 0.786 |
| Audio eval (`72`, `10`) | **`HDBSCAN_min3`** | 12 | 6 | **0** | `[17, 8, 7, 5, 4, 4, 4, 4]` | 0.906 | **0.560** | **0.793** |
| Audio eval (`72`, `10`) | `Agglom_k4` | 4 | 0 | 1 | `[55, 10, 5, 2]` | 0.627 | 0.066 | 0.318 |
| Image eval (`56`, `6`) | `DBSCAN_0.45` | 8 | **27** | 4 | `[9, 6, 3, 3, 2, 2, 2, 2]` | **0.986** *(inflated)* | 0.100 | 0.442 |
| Image eval (`56`, `6`) | `HDBSCAN_min2` | 14 | 12 | **7** | `[9, 4, 4, 4, 3, 3, 3, 2]` | 0.933 | 0.202 | **0.575** |
| Image eval (`56`, `6`) | **`HDBSCAN_min3`** | 8 | 19 | **0** | `[9, 7, 4, 4, 4, 3, 3, 3]` | 0.882 | 0.210 | 0.525 |
| Image eval (`56`, `6`) | `Agglom_k4` | 4 | 0 | 0 | `[33, 16, 6, 1]` | 0.668 | **0.217** | 0.314 |

**Verdict:** Purity alone overstates clustering quality whenever `k` is large or many pairs exist. `HDBSCAN_min3` eliminates size-2 pair inflation and achieves equal-or-better ARI on both audio (`0.560`) and image (`0.210`). All clustering algorithms are strictly unsupervised (ground-truth labels used only post-hoc for auditing).

## 5. Audio Noise Pre-Gate 5-Fold Outer CV
- Outer 5-fold GroupKFold F1 scores (160 known ESC-50 clips): **`[0.9697, 0.9333, 1.0000, 1.0000, 0.9677]`**
- **Mean F1:** **`0.9742 ± 0.0248`**
- Single falsely suppressed unknown clip: **`2-108763-A-9.wav` (`crow`, `p_noise = 0.5123`)**.
