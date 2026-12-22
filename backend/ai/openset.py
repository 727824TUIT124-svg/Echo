"""
Shared, modular Open-Set Recognition Framework for all EchoTrace modalities.

Supports:
- Maximum Softmax Probability (MSP) rejection
- Temperature-scaled MSP rejection
- Cosine centroid distance
- Regularized Mahalanobis distance (Ledoit-Wolf shrinkage covariance)
- Energy-based OOD scoring
- Class-specific confidence thresholds (when independently justified)

All outputs strictly distinguish uncertain / unfamiliar_review observations
from confirmed new species discoveries.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import normalize

NoveltyMethod = Literal[
    "msp",
    "temperature_msp",
    "cosine_distance",
    "mahalanobis",
    "energy",
    "class_specific_msp",
]


@dataclass(frozen=True)
class OpenSetConfig:
    model_version: str
    modality: str
    novelty_method: NoveltyMethod
    confidence_floor: float
    distance_threshold: float
    margin_threshold: float
    temperature: float = 1.0
    novelty_threshold: float | None = None
    class_floors: dict[str, float] = field(default_factory=dict)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(1e-6, float(temperature))
    z = logits / t
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def free_energy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Negative Helmholtz free energy; higher = more unfamiliar."""
    t = max(1e-6, float(temperature))
    scaled = logits / t
    m = scaled.max(axis=1)
    return -t * (m + np.log(np.sum(np.exp(scaled - m[:, None]), axis=1)))


class MahalanobisScorer:
    """Shared-covariance Ledoit-Wolf Mahalanobis distance to nearest class centroid."""

    def __init__(self) -> None:
        self.means_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None
        self.classes_: list[str] = []

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "MahalanobisScorer":
        classes = sorted(set(str(c) for c in y_train))
        self.classes_ = classes
        means = np.stack([x_train[y_train == c].mean(axis=0) for c in classes])
        centered = np.vstack([x_train[y_train == c] - means[i] for i, c in enumerate(classes)])
        lw = LedoitWolf().fit(centered)
        self.means_ = means
        self.precision_ = lw.precision_
        return self

    def min_distance(self, x: np.ndarray) -> np.ndarray:
        if self.means_ is None or self.precision_ is None:
            raise RuntimeError("MahalanobisScorer must be fit before calling min_distance.")
        x2 = np.atleast_2d(x).astype(np.float64)
        dists = np.zeros((len(x2), len(self.classes_)), dtype=np.float64)
        for i, mu in enumerate(self.means_):
            diff = x2 - mu
            dists[:, i] = np.sqrt(np.maximum(0.0, np.sum((diff @ self.precision_) * diff, axis=1)))
        return dists.min(axis=1)


class LinearOpenSetModel:
    """
    Wraps a frozen linear head (`classes`, `center`, `scale`, `W`, `b`, `centroids`)
    with a configurable OpenSetConfig and optional MahalanobisScorer.
    """

    def __init__(
        self,
        params: dict[str, np.ndarray],
        config: OpenSetConfig,
        mahalanobis: MahalanobisScorer | None = None,
    ) -> None:
        self.params = params
        self.config = config
        self.mahalanobis = mahalanobis
        self.classes = [str(c) for c in params["classes"].tolist()]

    def transform(self, x: np.ndarray) -> np.ndarray:
        return normalize((np.atleast_2d(x).astype(np.float64) - self.params["center"]) / self.params["scale"])

    def logits(self, x_norm: np.ndarray) -> np.ndarray:
        return x_norm @ self.params["W"].T + self.params["b"]

    def predict_batch(self, x: np.ndarray) -> list[dict[str, Any]]:
        x_norm = self.transform(x)
        z = self.logits(x_norm)
        raw_p = softmax(z, temperature=1.0)
        cal_p = softmax(z, temperature=self.config.temperature)
        cos_dist = 1.0 - (x_norm @ self.params["centroids"].T).max(axis=1)
        en = free_energy(z, temperature=self.config.temperature)
        mah = self.mahalanobis.min_distance(x_norm) if self.mahalanobis is not None else None

        order = cal_p.argsort(axis=1)
        top_idx = order[:, -1]
        second_idx = order[:, -2]

        out: list[dict[str, Any]] = []
        method = self.config.novelty_method
        for i in range(len(x_norm)):
            pred_cls = self.classes[int(top_idx[i])]
            cal_conf = float(cal_p[i, int(top_idx[i])])
            raw_conf = float(raw_p[i, int(top_idx[i])])
            margin = float(cal_conf - cal_p[i, int(second_idx[i])])
            c_dist = float(cos_dist[i])
            e_val = float(en[i])
            m_dist = float(mah[i]) if mah is not None else None

            # Select novelty score & decision threshold according to configured method
            if method == "msp":
                novelty_score = 1.0 - raw_conf
                decision_threshold = 1.0 - self.config.confidence_floor
                flagged_novel = novelty_score > decision_threshold
            elif method == "temperature_msp":
                novelty_score = 1.0 - cal_conf
                decision_threshold = 1.0 - self.config.confidence_floor
                flagged_novel = novelty_score > decision_threshold
            elif method == "class_specific_msp":
                c_floor = self.config.class_floors.get(pred_cls, self.config.confidence_floor)
                novelty_score = 1.0 - cal_conf
                decision_threshold = 1.0 - c_floor
                flagged_novel = novelty_score > decision_threshold
            elif method == "cosine_distance":
                novelty_score = c_dist
                decision_threshold = self.config.distance_threshold
                flagged_novel = novelty_score > decision_threshold
            elif method == "mahalanobis":
                if m_dist is None or self.config.novelty_threshold is None:
                    raise ValueError("Mahalanobis novelty_method requires a fitted scorer and novelty_threshold.")
                novelty_score = m_dist
                decision_threshold = self.config.novelty_threshold
                flagged_novel = novelty_score > decision_threshold
            elif method == "energy":
                if self.config.novelty_threshold is None:
                    raise ValueError("Energy novelty_method requires novelty_threshold.")
                novelty_score = e_val
                decision_threshold = self.config.novelty_threshold
                flagged_novel = novelty_score > decision_threshold
            else:
                raise ValueError(f"Unsupported novelty_method: {method}")

            # Distinguish unfamiliar_review vs uncertain vs known/noise/empty
            if flagged_novel:
                status = "unfamiliar_review"
                requires_review = True
                explanation = (
                    f"{method} novelty score ({novelty_score:.4f}) exceeded validated threshold "
                    f"({decision_threshold:.4f}). Flagged as an unfamiliar observation for expert review "
                    "— does NOT confirm a newly discovered species."
                )
            elif c_dist > self.config.distance_threshold or margin < self.config.margin_threshold:
                status = "uncertain"
                requires_review = True
                reason = (
                    f"centroid distance ({c_dist:.4f} > {self.config.distance_threshold:.4f})"
                    if c_dist > self.config.distance_threshold
                    else f"top-two probability margin ({margin:.4f} < {self.config.margin_threshold:.4f})"
                )
                explanation = f"Predicted '{pred_cls}', but marked uncertain due to {reason}; expert review recommended."
            else:
                status = "known"
                requires_review = False
                explanation = (
                    f"Matched reference class '{pred_cls}' within calibrated {method} threshold "
                    f"({novelty_score:.4f} <= {decision_threshold:.4f})."
                )

            top3 = np.argsort(cal_p[i])[::-1][:3]
            out.append(
                {
                    "status": status,
                    "predicted_class": pred_cls,
                    "calibrated_confidence": round(cal_conf, 4),
                    "raw_confidence": round(raw_conf, 4),
                    "novelty_score": round(novelty_score, 4),
                    "novelty_method": method,
                    "decision_threshold": round(float(decision_threshold), 4),
                    "cosine_distance": round(c_dist, 4),
                    "mahalanobis_distance": round(m_dist, 4) if m_dist is not None else None,
                    "energy_score": round(e_val, 4),
                    "margin": round(margin, 4),
                    "requires_review": requires_review,
                    "explanation": explanation,
                    "model_version": self.config.model_version,
                    "top_matches": [
                        {"class": self.classes[int(j)], "score": round(float(cal_p[i, int(j)]), 4)}
                        for j in top3
                    ],
                }
            )
        return out
