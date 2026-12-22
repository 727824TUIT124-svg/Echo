# EchoTrace — Modular Open-Set AI Architecture

Implemented in [backend/ai/openset.py](backend/ai/openset.py).

## Design Principles
1. **Shared interface, modality-specific thresholds:** Every modality configures its own `OpenSetConfig`; no single arbitrary threshold is shared across audio, image, and frog models.
2. **Multiple validated novelty scorers:**
   - `msp`: Maximum Softmax Probability rejection (`1 - max p`)
   - `temperature_msp`: Temperature-scaled MSP (`1 - max softmax(z / T)`)
   - `class_specific_msp`: Per-class confidence floor overrides (`class_floors`)
   - `cosine_distance`: `1 - max cosine similarity to normalized class centroids`
   - `mahalanobis`: Regularized shared-covariance Ledoit-Wolf Mahalanobis distance (`MahalanobisScorer`)
   - `energy`: Negative Helmholtz free energy (`-T * logsumexp(z / T)`)
3. **Honest status semantics:**
   - `known`: Within validated novelty threshold, cosine distance, and top-two margin.
   - `uncertain`: Passed novelty threshold, but flagged due to high centroid distance or narrow top-two margin (requires review).
   - `unfamiliar_review`: Exceeded novelty threshold — **flagged for expert review, never claimed as a newly discovered species.**

## Standardized Output Schema
Every prediction from `LinearOpenSetModel.predict_batch()` emits:
```json
{
  "status": "unfamiliar_review",
  "predicted_class": "bobcat",
  "calibrated_confidence": 0.3524,
  "raw_confidence": 0.3524,
  "novelty_score": 0.6476,
  "novelty_method": "msp",
  "decision_threshold": 0.2906,
  "cosine_distance": 0.907,
  "mahalanobis_distance": null,
  "energy_score": -1.62,
  "margin": 0.0303,
  "requires_review": true,
  "explanation": "...",
  "model_version": "image_baseline_v1",
  "top_matches": [{"class": "bobcat", "score": 0.3524}, ...]
}
```

## Model Comparison Laboratory
[backend/ai/lab.py](backend/ai/lab.py) catalogs all baseline and candidate models with SHA-256 checksums, dataset split metadata, training configurations, threshold setups, and `compare_audio_embedding()` for running baseline vs. candidate models on identical inputs.
