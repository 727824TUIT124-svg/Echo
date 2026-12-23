import hashlib
import threading
from pathlib import Path
from typing import Any

import numpy as np

from backend.utils.config import ENCODER_SPECS, ROOT_DIR, TASKS
from backend.utils.logging import get_logger

log = get_logger("echotrace.registry")

REQUIRED_MODEL_KEYS = ("classes", "center", "scale", "W", "b", "centroids", "floor", "threshold", "margin")


class ModelUnavailableError(RuntimeError):
    """Raised when a required model or ONNX encoder is missing or fails to initialize."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    """Thread-safe lifecycle manager for EchoTrace classifiers and ONNX encoders."""

    def __init__(self, root_dir: Path = ROOT_DIR) -> None:
        self.root_dir = root_dir
        self._lock = threading.RLock()
        self._infer_locks = {
            "audio": threading.Lock(),
            "image": threading.Lock(),
        }
        self._classifiers: dict[str, dict[str, np.ndarray]] = {}
        self._encoders: dict[str, Any] = {}
        self._encoder_status: dict[str, dict[str, Any]] = {}
        self._classifier_status: dict[str, dict[str, Any]] = {}

    def _load_classifier(self, task: str) -> dict[str, np.ndarray]:
        path = self.root_dir / f"{task}_model.npz"
        if not path.exists():
            self._classifier_status[task] = {
                "ready": False,
                "reason": f"Missing classifier file: {path.name}",
            }
            raise ModelUnavailableError(f"Classifier file '{path.name}' is missing.")
        with np.load(path, allow_pickle=False) as archive:
            missing = [k for k in REQUIRED_MODEL_KEYS if k not in archive.files]
            if missing:
                self._classifier_status[task] = {
                    "ready": False,
                    "reason": f"Classifier missing keys: {missing}",
                }
                raise ModelUnavailableError(f"Classifier '{path.name}' is missing keys: {missing}")
            data = {k: np.array(archive[k], copy=True) for k in REQUIRED_MODEL_KEYS}

        # Validate shapes, dimensions, finiteness, and strictly positive scaling parameters
        n_classes = int(data["classes"].shape[0])
        if data["center"].ndim != 1:
            raise ModelUnavailableError(f"Classifier '{path.name}' invalid 'center' ndim={data['center'].ndim}.")
        d = int(data["center"].shape[0])
        if n_classes < 2 or d < 1:
            raise ModelUnavailableError(f"Classifier '{path.name}' invalid shape: classes={n_classes}, dim={d}.")
        if data["scale"].shape != (d,):
            raise ModelUnavailableError(f"Classifier '{path.name}' 'scale' shape mismatch.")
        if data["W"].shape != (n_classes, d) or data["b"].shape != (n_classes,):
            raise ModelUnavailableError(f"Classifier '{path.name}' linear head shape mismatch.")
        if data["centroids"].shape != (n_classes, d):
            raise ModelUnavailableError(f"Classifier '{path.name}' centroids shape mismatch.")
        for k in ("center", "scale", "W", "b", "centroids", "floor", "threshold", "margin"):
            if not np.all(np.isfinite(data[k])):
                raise ModelUnavailableError(f"Classifier '{path.name}' contains non-finite values in '{k}'.")
        if not np.all(data["scale"] > 0.0):
            raise ModelUnavailableError(f"Classifier '{path.name}' contains non-positive values in 'scale'.")

        self._classifier_status[task] = {
            "ready": True,
            "sha256": _sha256_file(path),
            "classes": n_classes,
            "feature_dim": d,
            "validated": True,
            "floor": round(float(data["floor"]), 4),
            "threshold": round(float(data["threshold"]), 4),
            "margin": round(float(data["margin"]), 4),
        }
        return data

    def _load_encoder(self, kind: str) -> Any:
        spec = ENCODER_SPECS[kind]
        path = self.root_dir / spec["filename"]
        if not path.exists():
            self._encoder_status[kind] = {
                "ready": False,
                "file": spec["filename"],
                "reason": (
                    f"Missing encoder weights '{spec['filename']}'. "
                    "Download once while online using: "
                    "python -c \"from features import encoder; encoder('audio'); encoder('image')\""
                ),
            }
            raise ModelUnavailableError(self._encoder_status[kind]["reason"])

        actual_sha = _sha256_file(path)
        if actual_sha != spec["sha256"]:
            self._encoder_status[kind] = {
                "ready": False,
                "file": spec["filename"],
                "reason": f"SHA-256 checksum mismatch for '{spec['filename']}'. Refusing to load.",
            }
            raise ModelUnavailableError(self._encoder_status[kind]["reason"])

        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        except Exception as exc:
            self._encoder_status[kind] = {
                "ready": False,
                "file": spec["filename"],
                "reason": f"Failed to initialize ONNX session: {type(exc).__name__}",
            }
            raise ModelUnavailableError(self._encoder_status[kind]["reason"]) from exc

        self._encoder_status[kind] = {
            "ready": True,
            "file": spec["filename"],
            "sha256_verified": True,
            "expected_dim": spec["expected_dim"],
            "providers": session.get_providers(),
            "inputs": [i.name for i in session.get_inputs()],
            "outputs": [o.name for o in session.get_outputs()],
        }
        return session

    def warmup(self, load_encoders: bool = True) -> None:
        """Load classifiers and optionally verify/initialize local ONNX encoders without downloading."""
        with self._lock:
            for task in TASKS:
                try:
                    self._classifiers[task] = self._load_classifier(task)
                    log.info("Loaded classifier: %s", task)
                except ModelUnavailableError as exc:
                    log.warning("Classifier %s unavailable: %s", task, exc)

            if load_encoders:
                for kind in ("audio", "image"):
                    try:
                        self._encoders[kind] = self._load_encoder(kind)
                        log.info("Initialized ONNX encoder: %s (%s)", kind, ENCODER_SPECS[kind]["filename"])
                    except ModelUnavailableError as exc:
                        log.warning("Encoder %s unavailable: %s", kind, exc)

    def get_classifier(self, task: str) -> dict[str, np.ndarray]:
        if task not in TASKS:
            raise KeyError(f"Unknown classifier task: {task}")
        with self._lock:
            if task not in self._classifiers:
                self._classifiers[task] = self._load_classifier(task)
            return self._classifiers[task]

    def get_encoder(self, kind: str) -> Any:
        if kind not in ENCODER_SPECS:
            raise KeyError(f"Unknown encoder kind: {kind}")
        with self._lock:
            if kind not in self._encoders:
                self._encoders[kind] = self._load_encoder(kind)
            return self._encoders[kind]

    def run_encoder(self, kind: str, outputs: list[str] | None, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        session = self.get_encoder(kind)
        with self._infer_locks[kind]:
            return session.run(outputs, feeds)

    def health(self) -> dict[str, Any]:
        with self._lock:
            # Ensure status dicts are populated even if warmup wasn't run
            for task in TASKS:
                if task not in self._classifier_status:
                    try:
                        self._classifiers[task] = self._load_classifier(task)
                    except ModelUnavailableError:
                        pass
            for kind in ("audio", "image"):
                if kind not in self._encoder_status:
                    try:
                        self._encoders[kind] = self._load_encoder(kind)
                    except ModelUnavailableError:
                        pass

            encoders_ready = {k: bool(v.get("ready")) for k, v in self._encoder_status.items()}
            models_ready = {k: bool(v.get("ready")) for k, v in self._classifier_status.items()}
            return {
                "ok": all(models_ready.values()),
                "all_live_encoders_ready": all(encoders_ready.values()),
                "encoders": encoders_ready,
                "models": models_ready,
                "encoder_details": dict(self._encoder_status),
                "model_details": dict(self._classifier_status),
            }


registry = ModelRegistry()
