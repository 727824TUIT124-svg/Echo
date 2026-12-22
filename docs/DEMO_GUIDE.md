# EchoTrace — Hackathon Demonstration Guide & Known Limitations

## Quick Start (Beginner-Friendly)
1. Activate the Python environment or run `.\start_echotrace.ps1`.
2. Open `http://localhost:5173` in your browser.
3. (Optional, while online) Run `.\.venv\Scripts\python.exe download_models.py` to cache `yam.onnx` and `dino.onnx` for 100% offline audio & image inference.

## Live Demo Flow
1. **Overview**: Show real-time database telemetry, model status, and priority queue.
2. **Analysis Lab**: Upload an unfamiliar bird/frog audio clip or camera-trap image with station metadata. Inspect `UNFAMILIAR_BIOLOGICAL_CANDIDATE` decision, H1–H7 hypotheses, and click **Challenge Prediction** to see counterfactual stability.
3. **Acoustic Lab / Vision Lab**: Inspect waveform, Mel spectrogram, segment timeline, or image quality & saliency proposals.
4. **Unknown Universe**: Toggle between Audio (YAMNet) and Image (DINOv2) 3D embedding spaces and inspect DBSCAN clusters.
5. **Investigations**: Open `ECH-U-0001`, inspect the Priority Heuristic breakdown, and verify a species or mark interference into Negative Evidence Memory.
6. **Benchmark Lab**: Run a controlled noise or blur stress test on `audio`, `image`, or `frog` to demonstrate before/after F1 and AUROC resilience.

## Known Limitations
- Baseline classifiers are trained on ESC-50 (8 known classes), Caltech Camera Traps (4 known classes), and UCI Anuran Calls (22 MFCCs). Unseen regional species are flagged as `UNFAMILIAR_BIOLOGICAL_CANDIDATE` for expert verification rather than named automatically.
- Windowed audio classification scores temporal segments independently and does not perform blind source separation of simultaneous calls.
- Image bounding boxes use OpenCV saliency proposals unless MegaDetector is installed.
