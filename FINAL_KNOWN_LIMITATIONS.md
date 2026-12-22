# EchoTrace — Final Known Limitations

Explicit, non-exhaustive summary of what EchoTrace **cannot** currently claim:

1. **No External Field-Data Evaluation:** All reported metrics come from public benchmark subsets (`ESC-50`, `Caltech Camera Traps`, `UCI Anuran Calls MFCCs`). Field-ready accuracy is **not** claimed.
2. **No Confirmed New Species Discovery:** `unfamiliar_review` / `unfamiliar_biological` flags indicate out-of-distribution observations requiring expert review — **never** proof of a new species.
3. **No Live Adaption AutoScientist Cloud Run:** `adaption 0.21.0` SDK is installed and wired, but `ADAPTION_API_KEY` was unset (`cloud_executed: false`). The `0.8889` accuracy priority model is explicitly a local TF-IDF baseline (`local_baseline_not_adaption_trained`), evaluated on synthetic template prompts only.
4. **No Paired Real Multimodal Benchmark:** No synchronized audio+camera-trap dataset from identical animal events is bundled; multimodal fusion (`backend/ai/multimodal.py`) is an experimental review-triage architecture (`paired_event_validated: false`).
5. **No Raw-Audio Frog Species Recognition:** `frog_model.npz` consumes **22 pre-extracted ordered UCI Anuran MFCC features only** (`tabular_feature_vector_only`).
6. **Camera-Site Leakage in Original Image Split:** 11/50 camera sites overlap `train` ↔ `val`/`test`; site-disjoint CV macro-F1 is **`0.5820`** (vs. `0.7222` original), and the original proxy floor yields **`62.5%` known FPR** (`10/16`).
7. **Severe Session Shift & Single-Recording Test in Frog Dataset:** Each known species has only 1 `RecordID` in `test`; `AdenomeraAndre` shifted L2=`7.89` and scored **`0/372`** across every classifier tested.
8. **Small Evaluation Sample Sizes & Wide CIs:** Audio fold-5 test has `32` known clips (`AUROC 95% CI [0.8847, 1.0]`); Image test has `16` known images (`AUROC 95% CI [0.6037, 0.9099]`).
9. **YAMNet Embedding Collapse (`rooster` Confusion):** 7/10 missed audio unknowns (`cat`/`crow`) collapse to `0.932–0.942` cosine similarity to `rooster` (`0.978–0.9996` to individual `dog`/`rooster` train clips).
10. **No Source Separation or Multi-Animal Counting:** Overlapping vocalizations and individual counts are not separated or estimated.
11. **No Foundation SSL Training from Scratch:** EchoTrace uses frozen pretrained `YAMNet` & `DINOv2 Small` encoders plus lightweight unsupervised PCA whitening (`pretrained_foundation_model_trained: false`).
12. **Frame-Percentile SNR Caveat:** `analyze_audio_quality` reports `estimated_snr_db` using a `p90_p10_frame_rms_proxy`, which yields `0.0 dB` on stationary continuous pure tones.
