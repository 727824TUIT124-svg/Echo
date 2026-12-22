"""
Uncertainty quantification for Ghost Population site×species×wave occupancy estimates.
Combines Bernoulli posterior uncertainty, epistemic ensemble spread, and Shannon entropy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def quantify_uncertainty(preds: pd.DataFrame) -> pd.DataFrame:
    df = preds.copy()
    p = np.clip(df["psi_corrected"].to_numpy(), 1e-6, 1.0 - 1e-6)
    ep_std = df["psi_epistemic_std"].to_numpy()
    bern_var = p * (1.0 - p)

    # Predictive entropy H(psi) in bits [0, 1]
    entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))

    # Conservative 95% CI reflecting epistemic fold spread + small-sample margin
    eff_std = np.maximum(ep_std, 0.03)
    df["psi_entropy"] = np.round(entropy, 4)
    df["psi_bern_var"] = np.round(bern_var, 4)
    df["psi_ci_low"] = np.round(np.clip(p - 1.96 * eff_std, 0.0, 1.0), 4)
    df["psi_ci_high"] = np.round(np.clip(p + 1.96 * eff_std, 0.0, 1.0), 4)
    df["psi_ci_width"] = np.round(df["psi_ci_high"] - df["psi_ci_low"], 4)
    df["high_uncertainty"] = ((df["psi_entropy"] >= 0.72) | (df["n_informative"] <= 4)).astype(int)
    return df
