"""
Uncertainty quantification for Ghost Population site×species×wave occupancy estimates.

IMPORTANT:
The spread band `p ± 1.96 * max(epistemic_std, 0.03)` is a **heuristic ensemble-spread
interval** reflecting cross-fold parameter variation plus a small numerical floor.
It is NOT a statistically calibrated 95% confidence interval and must not be reported as one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

UNCERTAINTY_METHOD = "heuristic_ensemble_spread_not_calibrated_ci"


def quantify_uncertainty(preds: pd.DataFrame) -> pd.DataFrame:
    df = preds.copy()
    p = np.clip(df["psi_corrected"].to_numpy(), 1e-6, 1.0 - 1e-6)
    ep_std = df["psi_epistemic_std"].to_numpy()
    bern_var = p * (1.0 - p)

    # Predictive Shannon entropy H(psi) in bits [0, 1]
    entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))

    # Heuristic ensemble-spread band (NOT a calibrated 95% confidence interval)
    eff_std = np.maximum(ep_std, 0.03)
    df["psi_entropy"] = np.round(entropy, 4)
    df["psi_bern_var"] = np.round(bern_var, 4)
    df["psi_spread_low"] = np.round(np.clip(p - 1.96 * eff_std, 0.0, 1.0), 4)
    df["psi_spread_high"] = np.round(np.clip(p + 1.96 * eff_std, 0.0, 1.0), 4)
    df["psi_spread_width"] = np.round(df["psi_spread_high"] - df["psi_spread_low"], 4)
    df["uncertainty_interval_method"] = UNCERTAINTY_METHOD
    df["high_uncertainty"] = ((df["psi_entropy"] >= 0.72) | (df["n_informative"] <= 4)).astype(int)
    return df
