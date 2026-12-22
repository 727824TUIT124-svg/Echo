# EchoTrace — Requirements Coverage Checklist & Architecture Plan

## 1. Existing Starter Kit Audit
- **Functional**:
  - `features.py`: YAMNet (`yam.onnx`) and DINOv2-small (`dino.onnx`) ONNX feature extraction + SHA-256 verification + `ffmpeg` audio decoding (up to 300s, 16kHz mono).
  - `train.py`: Class-balanced LogisticRegression on L2-normalized features, centroid distance, validation quantile thresholding + proxy ROC thresholding (`floor`, `threshold`, `margin`), `decide()` returning `known`, `noise`, `empty_frame`, `ambiguous`, `unfamiliar_review`.
  - `infer.py`: 5-second window audio inference & single-image inference.
  - `clusters.py`: DBSCAN (`metric='cosine'`, `eps=0.45`) on queued `unfamiliar_review`/`ambiguous` items.
  - `prepare.py`, `data.py`, `custom.py`: Dataset downloaders & custom CSV training pipeline.
  - `app.py`: Minimal Streamlit fallback dashboard.
  - Pre-computed `*_features.npz`, `*_model.npz`, `*_metrics.json`, `*_predictions.csv`, `*_clusters.csv`.
- **Needs Implementation**:
  - Full FastAPI backend + SQLite persistence + OpenAPI docs.
  - React + TypeScript + Tailwind + Vite + Plotly/Recharts/Leaflet frontend (10 pages).
  - Open-set 4-decision + `EMPTY_FRAME` framework (`KNOWN_SPECIES`, `UNFAMILIAR_BIOLOGICAL_CANDIDATE`, `ENVIRONMENTAL_NOISE`, `AMBIGUOUS_OBSERVATION`, `EMPTY_FRAME`).
  - Signature **Challenge Prediction** counterfactual engine (audio & image transforms).
  - **Competing Hypothesis Engine** (H1–H7) with traceable measurable evidence.
  - **Discovery Memory** (persistent unfamiliar embeddings, case IDs `ECH-U-0001`, deduplication via file hash/recording/burst).
  - **Negative Evidence Memory** (expert-verified interference library).
  - **Multimodal Late-Fusion Engine** (compatible timestamp/geo pairing, quality-weighted, conflict-preserving).
  - **Investigation Priority Heuristic** (configurable weights: 30% novelty, 25% bio, 20% recurrence, 15% stability, 10% context).
  - **Surprise Challenge Readiness**: flexible CSV column mapping, batch processing, graceful missing metadata/modality handling, corrupt file protection, reference addition via UI.

## 2. Implementation Phases
- **P0**: Environment + Backup -> FastAPI backend + SQLite + preserved ML inference -> React foundation + all core routes + real audio/image upload + observation history + evidence display.
- **P1**: Challenge Prediction -> Competing Hypotheses (H1–H7) -> Unknown clustering (DBSCAN + PCA/UMAP) -> Discovery Memory & Cases (`ECH-U-XXXX`) -> Negative Evidence Memory -> Multimodal fusion -> Benchmark Lab with stress tests.
- **P2**: 3D Unknown Universe (Plotly) -> Discovery Atlas (React Leaflet + offline fallback) -> Species Library management -> Settings persistence -> Automated tests -> Docs & startup scripts.
