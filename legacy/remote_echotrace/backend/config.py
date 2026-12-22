from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "backend_data"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "echotrace.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TABULAR_EXTENSIONS = {".csv", ".json"}

NOISE_LABELS = {"wind", "rain", "thunderstorm", "engine"}

DEFAULT_SETTINGS = {
    "audio_window_seconds": 5.0,
    "audio_overlap_seconds": 0.0,
    "max_audio_seconds": 300.0,
    "uncertainty_floor_override": None,
    "distance_threshold_override": None,
    "margin_override": None,
    "clustering_eps": 0.45,
    "clustering_min_samples": 2,
    "similarity_threshold": 0.78,
    "negative_evidence_threshold": 0.80,
    "priority_weights": {
        "novelty": 0.30,
        "biological_evidence": 0.25,
        "independent_recurrence": 0.20,
        "prediction_stability": 0.15,
        "contextual_support": 0.10,
    },
    "model_version": "echotrace-v1.0-baseline",
}
