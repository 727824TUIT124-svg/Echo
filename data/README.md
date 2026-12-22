# EchoTrace Datasets

## `data/ghost_population/` (Mission 02 Bonus Mission — Untouched Raw CSVs)
Six supplied CSV tables for **THE GHOST POPULATION — Sampling-Bias Correction & Ecological Intelligence**:
- `sites.csv` — 120 sites across `NORTH`, `CENTRAL`, and `SOUTH` with `audit_cost`
- `species.csv` — 10 species (`SP01`–`SP10`) with guild, modality suitability, and `conservation_weight`
- `habitat_by_wave.csv` — canopy, fragmentation, disturbance, and water covariates across `W0`–`W3` (12 raw duplicates resolved in preprocessing)
- `reference_occupancy.csv` — CAL-only labels (60 sites × 10 species × 4 waves = 2,400 rows; 20 CAL + 20 BLIND per region)
- `surveys.csv` — 5,864 raw survey records (5,760 unique after dedup) including deliberately noisy durations/covariates
- `detector_outputs.csv` — 58,637 raw detector rows (57,600 unique after dedup) including missing detections, string booleans (`true`/`false`), and `%` scores

## Root Cached Feature Sets (Phase 1 Baseline)
`audio_features.npz`, `image_features.npz`, `frog_features.npz`, `meta.csv`, `images.csv`, `*_predictions.csv`, `*_clusters.csv`, and `*_metrics.json` are kept in the repository root for backward compatibility with `app.py`, `train.py`, `infer.py`, and `clusters.py`.
