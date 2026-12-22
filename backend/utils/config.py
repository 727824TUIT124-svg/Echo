import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

TASKS = ("audio", "image", "frog")
CLUSTER_TASKS = ("audio", "image")

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
AUDIO_EXTS = frozenset({".wav", ".mp3", ".ogg", ".flac", ".m4a"})

IMAGE_MIME_PREFIX = "image/"
AUDIO_MIME_PREFIX = "audio/"

# Configurable security & resource limits
MAX_AUDIO_BYTES = int(os.getenv("ECHOTRACE_MAX_AUDIO_BYTES", str(25 * 1024 * 1024)))  # 25 MB
MAX_IMAGE_BYTES = int(os.getenv("ECHOTRACE_MAX_IMAGE_BYTES", str(15 * 1024 * 1024)))  # 15 MB
MAX_AUDIO_DURATION_S = int(os.getenv("ECHOTRACE_MAX_AUDIO_DURATION_S", "300"))
AUDIO_SAMPLE_RATE = 16000
AUDIO_WINDOW_SAMPLES = 80000  # 5.0 seconds @ 16 kHz (matches original infer.py)
AUDIO_MIN_WINDOW_SAMPLES = 16000  # 1.0 second @ 16 kHz (matches original infer.py)
FFMPEG_TIMEOUT_S = int(os.getenv("ECHOTRACE_FFMPEG_TIMEOUT_S", "30"))
INFERENCE_TIMEOUT_S = int(os.getenv("ECHOTRACE_INFERENCE_TIMEOUT_S", "45"))
MAX_IMAGE_PIXELS = int(os.getenv("ECHOTRACE_MAX_IMAGE_PIXELS", "25000000"))  # ~5000x5000
MAX_IMAGE_SIDE = int(os.getenv("ECHOTRACE_MAX_IMAGE_SIDE", "8192"))
MAX_PREDICTION_LIMIT = 5000
FROG_FEATURE_COUNT = 22

# Optional environment-configured CORS origins (comma-separated)
_raw_origins = os.getenv(
    "ECHOTRACE_CORS_ORIGINS",
    "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:5173,http://localhost:5173",
)
CORS_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]

NOISE_LABELS = frozenset({"wind", "rain", "thunderstorm", "engine"})
EMPTY_LABEL = "empty"

# Expected SHA-256 checksums for external ONNX weights (copied from original features.py)
ENCODER_SPECS = {
    "audio": {
        "filename": "yam.onnx",
        "sha256": "1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19",
        "source": "https://huggingface.co/zeropointnine/yamnet-onnx",
        "expected_dim": 1024,
    },
    "image": {
        "filename": "dino.onnx",
        "sha256": "f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a",
        "source": "https://huggingface.co/onnx-community/dinov2-small",
        "expected_dim": 384,
    },
}

DATASET_PROVENANCE = {
    "audio": {
        "dataset": "ESC-50 (selected 10 categories, folds 1-3 train, 4 val, 5 test; cat & crow held out)",
        "encoder": "YAMNet ONNX (1024-dim mean-pooled embeddings @ 16 kHz)",
        "capability": "live_audio_inference",
    },
    "image": {
        "dataset": "Caltech Camera Traps (1 image/sequence; squirrel & rabbit proxy val; opossum & skunk held out)",
        "encoder": "DINOv2 Small ONNX (384-dim CLS embeddings, 224x224 bicubic)",
        "capability": "live_image_inference",
    },
    "frog": {
        "dataset": "UCI Anuran Calls MFCCs (grouped by RecordID; ScinaxRuber & OsteocephalusOophagus held out)",
        "encoder": "None — consumes 22 pre-extracted ordered MFCC features directly",
        "capability": "tabular_feature_vector_only",
    },
}
