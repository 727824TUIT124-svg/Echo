# EchoTrace — Final Adversarial Evaluation Audit

Audit date: 2026-12-22  
Role: Independent adversarial ML audit for **OOTY HACKS 2026 — Mission 02: Beyond the Canopy**.

## Executive Verdict
**EchoTrace is reproducible, transparently scoped, and technically defensible for automated evaluation — with explicitly documented, non-hidden limitations.** Every baseline metric reproduced to `0.00e+00`, all 8 core original model/feature/ONNX SHA-256 checksums matched identically, all `31 / 31` automated tests passed, and two real code bugs discovered during this audit were fixed and regression-tested. However, **external field validation, paired real multimodal benchmarks, and live Adaption AutoScientist cloud execution have NOT been performed** and must not be claimed.

## Summary of Issues Found (Severity-Ranked)

| ID | Severity | Affected File | Evidence | Status / Concrete Fix |
| --- | :---: | --- | --- | --- |
| **AUD-01** | **HIGH** | `experiments/candidates/audio_model_candidate_v2.npz` | Paired temperature-scaled probabilities (`T=0.5743`) with **raw** `q20` floor (`0.5270`), dropping unknown recall `72.5% → 50.0%`. True `T=0.5743`-scaled `q20` floor is **`0.7703`** (`97.5%` TPR, `9.38%` FPR). | **Preserved untouched & NOT promoted**; documented exact bug and fix (`0.7703`). |
| **AUD-02** | **HIGH** | `backend/ai/multimodal.py` | When both audio and image were `unfamiliar_review` (`frog` 0.28 + `raccoon` 0.35), `cross_modal_consistency == "taxonomic_conflict"` masked `unfamiliar_biological` behind `requires_expert_review`. | **FIXED** in `backend/ai/multimodal.py` (prioritized joint `unfamiliar_biological` before conflict); regression test added in `backend/tests/test_phase4.py`. |
| **AUD-03** | **HIGH** | `image_features.npz` (original split from `data.py`) | **11 of 50 camera sites** cross between `train` and `val`/`test` (60 same-site pairs; **0 within 24h**). Closed macro-F1 drops **`0.7222 → 0.5820`** under site-disjoint 5-fold CV. | **Documented** in `DATA_LEAKAGE_AUDIT.md` & `MODEL_CARD.md`; requires future site-disjoint re-split. |
| **AUD-04** | **HIGH** | `backend/ai/ssl_clustering.py` / Phase 4 report | `HDBSCAN_min2` purity (`0.975` audio / `0.933` image) is inflated by micro-clusters & size-2 pairs (`8` pairs audio, `7` pairs image). True ARI is **`0.541`** audio / **`0.202`** image. `DBSCAN_eps0.45` image purity (`0.986`) hides `48.2%` noise drop & ARI **`0.100`**. | **Documented** with full cluster-size, pair-count, ARI, and NMI breakdown in `METRIC_REPRODUCIBILITY_REPORT.md`. `HDBSCAN_min3` (0 pairs) yields higher ARI (`0.560` audio / `0.210` image). |
| **AUD-05** | **MEDIUM** | `experiments/run_phase3.py` vs `run_phase4_science.py` | Frog Mahalanobis AUROC appeared as `0.7479` (PR-AUC `0.4181`) in Phase 3 vs `0.8868` (PR-AUC `0.7525`) in Phase 4. **Both are real**: Phase 3 used **unnormalized** z-score features; Phase 4 used **L2-normalized** z-score features (matching `LinearOpenSetModel.transform`). | **Reconciled & documented** in `METRIC_REPRODUCIBILITY_REPORT.md`. |
| **AUD-06** | **MEDIUM** | `backend/ai/acoustic.py` | Frame-percentile SNR (`p90/p10`) returns `0.0 dB` on stationary continuous pure sine waves (`1 kHz tone`). | **FIXED** by explicitly tagging `"snr_method": "p90_p10_frame_rms_proxy"`; regression test added. |
| **AUD-07** | **MEDIUM** | Git repo / `727824TUIT124-svg/Echo.git` | Phase 4 files are currently **untracked/uncommitted** in local working tree, and push to GitHub failed HTTP 403 under cached `m-dan686` credentials. | Documented in `CLEAN_ENVIRONMENT_REPRODUCIBILITY.md`; commit + push once repo permissions are granted. |
| **AUD-08** | **MEDIUM** | Adaption Cloud (`ADAPTION_API_KEY`) | Official `adaption 0.21.0` SDK is installed & wired, but **`ADAPTION_API_KEY` is unset**; cloud execution is **`NOT EXECUTED`**. | Explicitly flagged across all reports; local reasoning baseline is tagged `local_baseline_not_adaption_trained`. |
| **AUD-09** | **LOW** | `experiments/run_phase4_science.py` | `noise_vs_bio_pregate` falsely suppressed **`1/40` unknown fauna clip** (`2-108763-A-9.wav`, `crow`, `p_noise=0.5123`). | Verified outer 5-fold CV mean F1 **`0.9742 ± 0.0248`**; documented exact suppressed clip. |

## Verification Matrix
- **Original baseline files unchanged (SHA-256)**: `audio_model.npz`, `image_model.npz`, `frog_model.npz`, `audio_features.npz`, `image_features.npz`, `frog_features.npz`, `yam.onnx`, `dino.onnx` — **8/8 OK**.
- **Duplicate feature vectors (5 dp)**: Audio `0`, Image `0`, Frog `0`.
- **Automated tests**: `31 / 31` passed in `7.760s`.
- **Live registry health**: `ok: True`, `encoders: {audio: True, image: True}`, `models: {audio: True, image: True, frog: True}`.

## Final Separation of Claims
- **Verified Results:** Baseline reproduction (`0.00e+00` diff), outer 5-fold ESC-50 CV (`0.8687 ± 0.0789`), noise pre-gate 5-fold CV (`0.9742 ± 0.0248`), site-disjoint image CV (`0.5820`), frog LOSO Mahalanobis (`0.8913` AUROC), DINOv2 occlusion flip consistency (`r=0.9937`), hybrid OOD metrics, ARI/NMI clustering audit.
- **Experimental / Unpromoted Results:** `audio_model_candidate_v2.npz` (raw-floor bug), `image_model_candidate_v2.npz` (degenerate threshold), `frog_candidate_v2.joblib` (`SVC_rbf` session shift), multimodal fusion scenarios (unpaired synthetic inputs), local TF-IDF reasoning baseline (`0.8889` acc on synthetic prompts).
- **Unsupported / NOT Claimed:** External field-data accuracy, confirmed new species discovery, raw-audio frog species recognition, supervised paired multimodal improvement, foundation SSL model training from scratch, live Adaption AutoScientist cloud fine-tuning.
