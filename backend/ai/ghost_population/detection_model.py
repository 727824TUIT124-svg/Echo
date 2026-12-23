"""
Detection-bias model separating P(y=1 | z=1, observation conditions) and
false-positive rate P(y=1 | z=0, observation conditions) using ONLY CAL sites.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.utils.sklearn_compat import make_logistic_regression

NUM_FEATURES = [
    "log_active_min",
    "effort_ratio",
    "noise_index",
    "obstruction_index",
    "rain_index",
    "modality_suitability",
    "audio_suitability",
    "camera_suitability",
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
]
CAT_FEATURES = ["modality", "firmware", "time_of_day", "wave"]


def _build_detection_pipeline(c_val: float = 1.0) -> Pipeline:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUM_FEATURES),
            ("cat", cat_pipe, CAT_FEATURES),
        ]
    )
    return Pipeline([("pre", pre), ("clf", make_logistic_regression(c_val=c_val, max_iter=1000))])


def _ece(y_true: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    n = len(y_true)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if m.any():
            total += (m.sum() / n) * abs(y_true[m].mean() - probs[m].mean())
    return float(total)


@dataclass
class DetectionBiasModel:
    p_det_model: Pipeline  # P(y=1 | z=1, obs)
    p_fp_model: Pipeline   # P(y=1 | z=0, obs)
    cv_metrics: dict[str, Any]

    def predict_rates(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        feats = df[NUM_FEATURES + CAT_FEATURES]
        p_det = np.clip(self.p_det_model.predict_proba(feats)[:, 1], 0.005, 0.995)
        p_fp = np.clip(self.p_fp_model.predict_proba(feats)[:, 1], 0.005, 0.995)
        # Enforce physical identifiability: true detection rate >= false positive rate
        p_det = np.maximum(p_det, p_fp + 0.005).clip(0.01, 0.995)
        return p_det, p_fp


def fit_detection_bias_model(obs: pd.DataFrame) -> DetectionBiasModel:
    """Fit and site-grouped CV evaluate P(y=1|z=1) and P(y=1|z=0) on CAL sites only."""
    cal_inf = obs[(obs["is_cal"]) & (obs["is_informative"] == 1)].copy()
    cal_inf["y"] = cal_inf["reported_detection"].astype(int)

    pos = cal_inf[cal_inf["occupied"] == 1].reset_index(drop=True)
    neg = cal_inf[cal_inf["occupied"] == 0].reset_index(drop=True)

    gkf = GroupKFold(n_splits=5)

    def cv_eval(subset: pd.DataFrame, c_val: float = 1.0) -> dict[str, Any]:
        oof = np.zeros(len(subset), dtype=np.float64)
        for tr_i, te_i in gkf.split(subset, subset["y"], groups=subset["site_id"]):
            pipe = _build_detection_pipeline(c_val=c_val)
            pipe.fit(subset.iloc[tr_i][NUM_FEATURES + CAT_FEATURES], subset.iloc[tr_i]["y"])
            oof[te_i] = pipe.predict_proba(subset.iloc[te_i][NUM_FEATURES + CAT_FEATURES])[:, 1]
        y_true = subset["y"].to_numpy()
        return {
            "n_surveys": int(len(subset)),
            "base_rate": round(float(y_true.mean()), 4),
            "brier": round(float(brier_score_loss(y_true, oof)), 4),
            "log_loss": round(float(log_loss(y_true, np.clip(oof, 1e-6, 1 - 1e-6))), 4),
            "ece": round(_ece(y_true, oof), 4),
            "roc_auc": round(float(roc_auc_score(y_true, oof)), 4),
            "mean_pred": round(float(oof.mean()), 4),
        }

    pos_cv = cv_eval(pos)
    neg_cv = cv_eval(neg)

    p_det_pipe = _build_detection_pipeline(c_val=1.0).fit(pos[NUM_FEATURES + CAT_FEATURES], pos["y"])
    p_fp_pipe = _build_detection_pipeline(c_val=1.0).fit(neg[NUM_FEATURES + CAT_FEATURES], neg["y"])

    # Compute mean P(y=1|z=1) by wave & firmware on CAL occupied sites to reveal sampling bias directly
    pos_with_p = pos.copy()
    pos_with_p["p_det_hat"] = p_det_pipe.predict_proba(pos[NUM_FEATURES + CAT_FEATURES])[:, 1]
    by_wave = {
        str(k): {
            "observed_det_rate": round(float(g["y"].mean()), 4),
            "mean_p_det_hat": round(float(g["p_det_hat"].mean()), 4),
            "mean_active_min": round(float(g["active_minutes_imputed"].mean()), 2),
            "mean_noise": round(float(g["noise_index"].mean()), 3),
            "mean_obstruction": round(float(g["obstruction_index"].mean()), 3),
        }
        for k, g in pos_with_p.groupby("wave")
    }
    by_fw = {
        str(k): {
            "n": int(len(g)),
            "observed_det_rate": round(float(g["y"].mean()), 4),
            "mean_p_det_hat": round(float(g["p_det_hat"].mean()), 4),
        }
        for k, g in pos_with_p.groupby("firmware")
    }
    by_mod = {
        str(k): {
            "n": int(len(g)),
            "observed_det_rate": round(float(g["y"].mean()), 4),
            "mean_p_det_hat": round(float(g["p_det_hat"].mean()), 4),
        }
        for k, g in pos_with_p.groupby("modality")
    }

    return DetectionBiasModel(
        p_det_model=p_det_pipe,
        p_fp_model=p_fp_pipe,
        cv_metrics={
            "true_detection_p_y1_given_z1": pos_cv,
            "false_positive_p_y1_given_z0": neg_cv,
            "bias_by_wave_on_occupied_cal": by_wave,
            "bias_by_firmware_on_occupied_cal": by_fw,
            "bias_by_modality_on_occupied_cal": by_mod,
        },
    )
