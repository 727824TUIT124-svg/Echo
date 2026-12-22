"""
Reproducible Model Comparison Laboratory & Experiment Registry.

Tracks baseline and candidate models with SHA-256 hashes, dataset split metadata,
training configs, thresholds, and real side-by-side inference comparison on the
exact same input vector/embedding.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from backend.ai.openset import LinearOpenSetModel, OpenSetConfig
from backend.utils.config import ROOT_DIR


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelLab:
    def __init__(self, root_dir: Path = ROOT_DIR) -> None:
        self.root_dir = root_dir

    def catalog(self) -> list[dict[str, Any]]:
        cand_dir = self.root_dir / "experiments" / "candidates"
        entries = [
            {
                "id": "audio_baseline_v1",
                "modality": "audio",
                "role": "baseline",
                "path": "audio_model.npz",
                "split": "ESC-50 folds 1-3 train, 4 val, 5 test; cat & crow held out",
                "config": "L2-norm LogisticRegression(C=10, class_weight='balanced')",
                "novelty_method": "msp",
                "temperature": 1.0,
                "status": "active",
            },
            {
                "id": "audio_candidate_v2",
                "modality": "audio",
                "role": "candidate",
                "path": "experiments/candidates/audio_model_candidate_v2.npz",
                "split": "ESC-50 folds 1-3 train, 4 val (T & q20 fit on val only), 5 test",
                "config": "Same weights + val temperature scaling (T=0.5743) + q20 floor (0.5270)",
                "novelty_method": "temperature_msp",
                "temperature": 0.5743,
                "status": "experimental_not_promoted",
            },
            {
                "id": "image_baseline_v1",
                "modality": "image",
                "role": "baseline",
                "path": "image_model.npz",
                "split": "Caltech Camera Traps (seq-disjoint; 11 sites overlap train/test!)",
                "config": "Centered L2-norm LogisticRegression(C=10, class_weight='balanced')",
                "novelty_method": "msp",
                "temperature": 1.0,
                "status": "active",
            },
            {
                "id": "image_candidate_v2",
                "modality": "image",
                "role": "candidate",
                "path": "experiments/candidates/image_model_candidate_v2.npz",
                "split": "Same split (C=5.0 chosen on val)",
                "config": "Centered L2-norm LogisticRegression(C=5.0) + val temperature scaling",
                "novelty_method": "temperature_msp",
                "temperature": 0.9548,
                "status": "rejected_degenerate_threshold",
            },
            {
                "id": "frog_baseline_v1",
                "modality": "frog_features",
                "role": "baseline",
                "path": "frog_model.npz",
                "split": "UCI Anuran MFCCs grouped by RecordID (1 recording/species in test)",
                "config": "Standardized L2-norm LogisticRegression(C=10, class_weight='balanced')",
                "novelty_method": "msp",
                "temperature": 1.0,
                "status": "active_tabular_only",
            },
            {
                "id": "frog_candidate_v2_svc",
                "modality": "frog_features",
                "role": "candidate",
                "path": "experiments/candidates/frog_candidate_v2.joblib",
                "split": "Same RecordID split (selected by 5-fold GroupKFold CV on train+val)",
                "config": "StandardScaler + SVC(kernel='rbf', C=3.0, class_weight='balanced')",
                "novelty_method": "msp",
                "temperature": 1.0,
                "status": "experimental_not_promoted",
            },
        ]

        out = []
        for e in entries:
            full_path = self.root_dir / e["path"]
            item = dict(e)
            item["exists"] = full_path.exists()
            item["sha256"] = _sha256(full_path)
            if full_path.exists() and full_path.suffix == ".npz":
                with np.load(full_path, allow_pickle=False) as q:
                    item["thresholds"] = {
                        "floor": round(float(q["floor"]), 4),
                        "distance_threshold": round(float(q["threshold"]), 4),
                        "margin": round(float(q["margin"]), 4),
                    }
                    item["class_count"] = int(len(q["classes"]))
            out.append(item)
        return out

    def compare_audio_embedding(self, embedding: np.ndarray) -> dict[str, Any]:
        """Compare audio baseline vs audio_model_candidate_v2 on the exact same YAMNet embedding."""
        base_path = self.root_dir / "audio_model.npz"
        cand_path = self.root_dir / "experiments" / "candidates" / "audio_model_candidate_v2.npz"
        with np.load(base_path, allow_pickle=False) as b:
            base_params = {k: np.array(b[k], copy=True) for k in b.files}
        with np.load(cand_path, allow_pickle=False) as c:
            cand_params = {k: np.array(c[k], copy=True) for k in c.files}

        base_model = LinearOpenSetModel(
            base_params,
            OpenSetConfig(
                model_version="audio_baseline_v1",
                modality="audio",
                novelty_method="msp",
                confidence_floor=float(base_params["floor"]),
                distance_threshold=float(base_params["threshold"]),
                margin_threshold=float(base_params["margin"]),
                temperature=1.0,
            ),
        )
        cand_model = LinearOpenSetModel(
            cand_params,
            OpenSetConfig(
                model_version="audio_candidate_v2",
                modality="audio",
                novelty_method="temperature_msp",
                confidence_floor=float(cand_params["floor"]),
                distance_threshold=float(cand_params["threshold"]),
                margin_threshold=float(cand_params["margin"]),
                temperature=float(cand_params["temperature"]),
            ),
        )

        return {
            "baseline": base_model.predict_batch(embedding)[0],
            "candidate": cand_model.predict_batch(embedding)[0],
        }
