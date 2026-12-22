"""
Temporal trend analysis (W0 -> W3) distinguishing genuine local species losses
from observation-system failures and habitat-associated declines.
Never labels a species locally extinct solely from missing detections.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def analyze_temporal_trends(preds: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    w0 = preds[preds["wave"] == "W0"][
        [
            "site_id", "species_id", "region", "split", "is_cal", "audit_cost",
            "conservation_weight", "guild", "psi_corrected", "naive_det_rate",
            "mean_p_det", "canopy_fraction", "disturbance_index", "fragmentation",
            "p_detect_at_least_once",
        ]
    ].rename(
        columns={
            "psi_corrected": "psi_w0",
            "naive_det_rate": "naive_w0",
            "mean_p_det": "pdet_w0",
            "canopy_fraction": "canopy_w0",
            "disturbance_index": "disturb_w0",
            "fragmentation": "frag_w0",
            "p_detect_at_least_once": "pdet_once_w0",
        }
    )

    w3 = preds[preds["wave"] == "W3"][
        [
            "site_id", "species_id", "psi_corrected", "psi_entropy", "psi_ci_low", "psi_ci_high",
            "naive_det_rate", "mean_p_det", "canopy_fraction", "disturbance_index",
            "fragmentation", "n_informative", "n_zero_effort", "p_detect_at_least_once",
            "high_uncertainty",
        ]
    ].rename(
        columns={
            "psi_corrected": "psi_w3",
            "naive_det_rate": "naive_w3",
            "mean_p_det": "pdet_w3",
            "canopy_fraction": "canopy_w3",
            "disturbance_index": "disturb_w3",
            "fragmentation": "frag_w3",
            "p_detect_at_least_once": "pdet_once_w3",
        }
    )

    tr = w0.merge(w3, on=["site_id", "species_id"], how="inner")
    tr["delta_psi"] = tr["psi_w3"] - tr["psi_w0"]
    tr["delta_naive"] = tr["naive_w3"].fillna(0.0) - tr["naive_w0"].fillna(0.0)
    tr["delta_pdet"] = tr["pdet_w3"] - tr["pdet_w0"]
    tr["delta_canopy"] = tr["canopy_w3"] - tr["canopy_w0"]
    tr["delta_disturb"] = tr["disturb_w3"] - tr["disturb_w0"]
    tr["delta_frag"] = tr["frag_w3"] - tr["frag_w0"]
    tr["loss_probability"] = np.clip(tr["psi_w0"] * (1.0 - tr["psi_w3"]), 0.0, 1.0)

    def classify(row: pd.Series) -> str:
        d_psi = float(row["delta_psi"])
        d_naive = float(row["delta_naive"])
        d_pdet = float(row["delta_pdet"])
        hab_degrade = (float(row["delta_canopy"]) <= -0.08) or (float(row["delta_disturb"]) >= 0.10) or (float(row["delta_frag"]) >= 0.08)

        if d_psi <= -0.25 and row["psi_w0"] >= 0.45:
            return "habitat_associated_decline" if hab_degrade else "likely_genuine_local_loss"
        if d_naive <= -0.20 and d_psi > -0.15 and d_pdet <= -0.05:
            return "possible_observation_failure"
        if row["high_uncertainty"] == 1 or (row["psi_w3"] >= 0.25 and row["psi_w3"] <= 0.75):
            return "uncertain_requires_investigation"
        if hab_degrade and d_psi <= -0.10:
            return "habitat_associated_decline"
        return "stable_or_increasing"

    tr["trend_class"] = tr.apply(classify, axis=1)

    # Regional & species-level summaries
    by_region = {
        str(reg): {
            "mean_psi_w0": round(float(g["psi_w0"].mean()), 4),
            "mean_psi_w3": round(float(g["psi_w3"].mean()), 4),
            "mean_delta_psi": round(float(g["delta_psi"].mean()), 4),
            "mean_delta_naive": round(float(g["delta_naive"].mean()), 4),
            "mean_delta_pdet": round(float(g["delta_pdet"].mean()), 4),
            "mean_delta_canopy": round(float(g["delta_canopy"].mean()), 4),
            "trend_counts": g["trend_class"].value_counts().to_dict(),
        }
        for reg, g in tr.groupby("region")
    }
    by_species = {
        str(sp): {
            "guild": str(g["guild"].iloc[0]),
            "conservation_weight": int(g["conservation_weight"].iloc[0]),
            "mean_psi_w0": round(float(g["psi_w0"].mean()), 4),
            "mean_psi_w3": round(float(g["psi_w3"].mean()), 4),
            "mean_delta_psi": round(float(g["delta_psi"].mean()), 4),
            "mean_delta_naive": round(float(g["delta_naive"].mean()), 4),
            "mean_delta_pdet": round(float(g["delta_pdet"].mean()), 4),
            "n_genuine_loss_sites": int((g["trend_class"] == "likely_genuine_local_loss").sum()),
            "n_obs_failure_sites": int((g["trend_class"] == "possible_observation_failure").sum()),
        }
        for sp, g in tr.groupby("species_id")
    }

    summary = {
        "total_site_species_pairs": int(len(tr)),
        "overall_trend_counts": tr["trend_class"].value_counts().to_dict(),
        "by_region": by_region,
        "by_species": by_species,
    }
    return tr, summary
