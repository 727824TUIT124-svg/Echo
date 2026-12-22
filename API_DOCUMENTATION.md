# EchoTrace API Documentation

Base URL (default): `http://127.0.0.1:8000`  
All API responses are JSON, include `X-Request-ID`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: same-origin`, and `X-Frame-Options: SAMEORIGIN`, and never expose internal filesystem paths or stack traces.

## Provenance Convention
- `historical_evaluation`: Metrics computed from cached `*_features.npz` + `*_model.npz` splits.
- `cached_predictions`: Pre-generated rows loaded from `*_predictions.csv` or `*_clusters.csv`.
- `live_inference`: Real-time model output produced for the caller's uploaded file or feature vector.

## Endpoints

### `GET /api/health`
Verifies classifier `.npz` loading, ONNX encoder SHA-256 checksums, actual `onnxruntime` session initialization, and available optional looping `.mp4` videos. Returns `200` when all classifiers are ready, `503` otherwise.

### `GET /api/overview`
Returns summary metrics, classes, thresholds, provenance (`historical_evaluation`), capability tags, prediction counts, and cluster summaries for `audio`, `image`, and `frog`.

### `GET /api/metrics/{task}`
- `task`: `audio` | `image` | `frog` (`404` otherwise).
- Returns full reproduced metrics (`closed_accuracy`, `closed_macro_precision`, `closed_macro_recall`, `closed_macro_f1`, `confidence_auroc`, `confidence_pr_auc`, `distance_auroc`, `distance_pr_auc`, `unknown_tpr_any_review`, `known_fpr_any_review`, `matches_saved_metrics`), `confusion_matrix`, `splits`, `thresholds`, and `leakage_audit`.

### `GET /api/predictions/{task}?limit=200&status=...`
- `limit`: integer in `[1, 5000]` (`400` if invalid).
- `status`: optional filter (`known`, `unfamiliar_review`, `ambiguous`, `noise`, `empty_frame`).
- Returns `cached_predictions` from `{task}_predictions.csv`.

### `GET /api/unknowns/{task}?limit=200`
Returns only rows flagged for expert review (`unfamiliar_review`, `ambiguous`, `uncertain`) from `{task}_predictions.csv`.

### `GET /api/distribution/{task}`
Returns aggregated counts grouped by `truth`, `predicted_class`, `status`, and `split` from `{task}_predictions.csv`.

### `GET /api/clusters/{task}`
- `task`: `audio` | `image` (`404` for `frog`).
- Returns DBSCAN review-queue nodes (`eps=0.45`, `min_samples=2`, `-1` = unassigned) enriched with evaluation metadata.

### `POST /api/predict/audio`
Multipart form upload with field `file`.
- Allowed extensions: `.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a` (validated by magic bytes + MIME + size cap `ECHOTRACE_MAX_AUDIO_BYTES`, default 25 MB).
- Decodes to mono 16 kHz capped at `ECHOTRACE_MAX_AUDIO_DURATION_S` (default 300 s), splits into 5 s windows, runs genuine `yam.onnx` + `audio_model.npz`.
- Returns `waveform` envelope, `clip_summary` (duration-weighted aggregate), and per-segment `results[]`.

### `POST /api/predict/image`
Multipart form upload with field `file`.
- Allowed extensions: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp` (validated by magic bytes, MIME, size cap `ECHOTRACE_MAX_IMAGE_BYTES` default 15 MB, side cap `8192px`, pixel cap `25M`).
- Runs genuine `dino.onnx` (EXIF transpose, RGB, 224×224 bicubic, ImageNet norm) + `image_model.npz`.
- Returns `image_dimensions` and `results[0]`.

### `POST /api/predict/frog`
JSON body: `{ "features": [f0, f1, ..., f21] }` (exactly 22 finite numeric UCI Anuran MFCC values).
- Explicitly returns `"capability": "tabular_feature_vector_only"`.
- Does **not** accept arbitrary audio uploads.

### `POST /api/predict`
Backward-compatible unified audio/image multipart endpoint delegating directly to the validated audio/image services.

## Standardized Decision Schema
Every object inside `results[]` includes:
- Legacy fields: `status`, `closest_prediction`, `score`, `distance`, `score_floor`, `threshold`
- Upgraded fields: `predicted_class`, `confidence`, `novelty_score` (`1 - confidence`), `margin`, `margin_threshold`, `requires_review`, `explanation`, `top_matches` (top 3 classes + scores)
- Audio segments also include `start` and `end` (seconds).

## Error Codes
- `400`: Invalid upload, corrupt media, unsupported format, bad magic bytes, invalid `limit`, invalid frog vector.
- `404`: Unknown task or API route.
- `503`: Missing/corrupt model or ONNX encoder, or missing FFmpeg.
- `504`: Decoding or inference exceeded configured timeout.
- `500`: Unexpected internal error (sanitized with `request_id`).
