# EchoTrace — Complete Available Project Package

## What is included

- `app.py` — Streamlit web interface for uploading wildlife audio and camera-trap images, displaying predictions and exporting review results.
- `infer.py` — inference layer used by the interface and command line.
- `train.py` — training, scoring, confidence thresholds and open-set review logic.
- `features.py` — audio/image preprocessing and ONNX encoder loading.
- `prepare.py`, `data.py`, `custom.py` — dataset preparation and custom training utilities.
- `clusters.py` — exploratory grouping of observations queued for review.
- `audio_model.npz`, `image_model.npz`, `frog_model.npz` — trained classifier parameters.
- `*_features.npz`, `*_predictions.csv`, `*_metrics.json`, `*_clusters.csv` — cached feature sets and generated evaluation outputs.
- `README.md` — detailed setup, training, usage, data attribution and limitations.
- `requirements.txt` — Python dependencies.

## Architecture in this package

This version uses a single Streamlit application as the frontend. The Streamlit UI calls the Python inference functions directly (`app.py` → `infer.py` → `features.py` / `train.py`). This is the app-to-inference connectivity included here; it is not a separately deployed React frontend plus REST API backend, and it does not include a hosted database or realtime service.

## Run locally

1. Install Python 3.12.
2. Install FFmpeg and make sure `ffmpeg -version` works.
3. Open a terminal in this folder and run:

   ```bash
   python -m pip install -r requirements.txt
   python -m streamlit run app.py
   ```

4. For command-line inference:

   ```bash
   python infer.py "path/to/clip.wav"
   ```

5. To retrain the cached classifiers:

   ```bash
   python train.py
   ```

The first raw audio/image inference may need internet access to download the separately hosted YAMNet and DINOv2 ONNX encoder weights. The small task-specific classifier files (`*_model.npz`) are included in this ZIP.

## Important scope note

The bundled models are exploratory baseline classifiers trained on cached feature datasets. They are not a validated field-ready species discovery system. The README documents the supported labels, evaluation split design, limitations and data attribution. The package does not contain the original raw wildlife recordings/photos or the separately downloaded ONNX encoder weights.
