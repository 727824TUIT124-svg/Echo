# EchoTrace — Dataset Optimization Report

Source pipeline: [backend/integrations/adaption/dataset_optimizer.py](backend/integrations/adaption/dataset_optimizer.py)  
Artifacts: `experiments/adaption/echotrace_observations_raw.jsonl`, `experiments/adaption/echotrace_observations_cleaned.jsonl`

## Before vs. After Quality Audit
| Metric | Before | After | Notes |
| --- | :---: | :---: | --- |
| Total real records | 378 | 378 | 72 audio (`ESC-50`), 56 image (`CaltechCameraTraps`), 250 frog (`UCI_Anuran_MFCCs` capped sample) |
| Unique labels | 17 | 17 | Casing/whitespace normalized |
| Duplicates removed | — | 0 | Verified via SHA-256 fingerprint |
| Invalid rows dropped | — | 0 | Checked `source_id`, `label`, `modality`, `0 ≤ confidence ≤ 1` |
| Missing `site` | 322 | 322 flagged | **Never fabricated**; explicitly tagged `missing_location_or_timestamp` |
| Missing `timestamp` | 322 | 322 flagged | Only Caltech camera-trap records include real site/timestamp |
| Max:Min class imbalance ratio | — | **62.5 : 1** | Documented for downstream weighting |
| Mean metadata completeness | — | **0.659** | Out of 5 fields (`site`, `timestamp`, `group`, `confidence`, `distance`) |
| Provenance preserved | Yes | Yes | `original_files_modified: false` |

## Status Distribution (Cleaned Cached Evaluation Records)
- `unfamiliar_review`: 269
- `known`: 83
- `noise`: 17
- `ambiguous`: 6
- `empty_frame`: 3
