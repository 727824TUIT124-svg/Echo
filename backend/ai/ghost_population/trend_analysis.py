"""
Temporal trend analysis (W0 -> W3) distinguishing model-inferred occupancy declines
from observation-system failures, habitat-associated declines, and insufficient data.

Safeguards:
- Missing detections are NEVER silently converted to 0.0 absence.
- Pairs lacking informative observations in W0 or W3 are labeled `insufficient_observations`.
- `loss_risk_score = psi_w0 * (1 - psi_w3)` is a heuristic marginal risk score,
  NOT a calibrated occupancy-transition or local-extinction probability.
- Never labels a species locally extinct solely from missing detections.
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
            "n_informative", "p_detect_at_least_once",
        ]
    ].rename(
        columns={
            "psi_corrected": "psi_w0",
            "naive_det_rate": "naive_w0",
            "mean_p_det": "pdet_w0",
            "canopy_fraction": "canopy_w0",
            "disturbance_index": "disturb_w0",
            "fragmentation": "frag_w0",
            "n_informative": "n_info_w0",
            "p_detect_at_least_once": "pdet_once_w0",
        }
    )

    w3 = preds[preds["wave"] == "W3"][
        [
            "site_id", "species_id", "psi_corrected", "psi_entropy",
            "psi_spread_low", "psi_spread_high", "uncertainty_interval_method",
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
            "n_informative": "n_info_w3",
            "p_detect_at_least_once": "pdet_once_w3",
        }
    )

    tr = w0.merge(w3, on=["site_id", "species_id"], how="inner")
    tr["delta_psi"] = tr["psi_w3"] - tr["psi_w0"]
    # Explicit missing-observation handling: NEVER fillna(0.0) on missing naive detection rates!
    tr["delta_naive"] = tr["naive_w3"] - tr["naive_w0"]
    tr["delta_pdet"] = tr["pdet_w3"] - tr["pdet_w0"]
    tr["delta_canopy"] = tr["canopy_w3"] - tr["canopy_w0"]
    tr["delta_disturb"] = tr["disturb_w3"] - tr["disturb_w0"]
    tr["delta_frag"] = tr["frag_w3"] - tr["frag_w0"]
    tr["has_comparable_waves"] = (
        (tr["n_info_w0"] > 0)
        & (tr["n_info_w3"] > 0)
        & tr["naive_w0"].notna()
        & tr["naive_w3"].notna()
    ).astype(int)
    # Heuristic marginal risk score (assumes independent wave marginals; NOT a calibrated transition probability)
    tr["loss_risk_score"] = np.clip(tr["psi_w0"] * (1.0 - tr["psi_w3"]), 0.0, 1.0)
    tr["loss_risk_method"] = "heuristic_marginal_product_not_transition_prob"

    def _safe_le(val: Any, thr: float) -> bool:
        return bool(pd.notna(val) and float(val) <= thr)

    def _safe_ge(val: Any, thr: float) -> bool:
        return bool(pd.notna(val) and float(val) >= thr)

    def classify(row: pd.Series) -> str:
        # Missing informative observations in either wave MUST NOT trigger loss/extinction claims
        if int(row["has_comparable_waves"]) == 0:
            return "insufficient_observations"

        d_psi = row["delta_psi"]
        d_naive = row["delta_naive"]
        d_pdet = row["delta_pdet"]
        psi_w0 = row["psi_w0"]
        psi_w3 = row["psi_w3"]
        if pd.isna(d_psi) or pd.isna(psi_w0) or pd.isna(psi_w3):
            return "insufficient_observations"

        hab_degrade = (
            _safe_le(row["delta_canopy"], -0.08)
            or _safe_ge(row["delta_disturb"], 0.10)
            or _safe_ge(row["delta_frag"], 0.08)
        )

        if _safe_le(d_psi, -0.25) and _safe_ge(psi_w0, 0.45):
            return "habitat_associated_decline" if hab_degrade else "likely_genuine_local_loss"
        if _safe_le(d_naive, -0.20) and float(d_psi) > -0.15 and _safe_le(d_pdet, -0.05):
            return "possible_observation_failure"
        if int(row["high_uncertainty"]) == 1 or (0.25 <= float(psi_w3) <= 0.75):
            return "uncertain_requires_investigation"
        if hab_degrade and _safe_le(d_psi, -0.10):
            return "habitat_associated_decline"
        return "stable_or_increasing"

    tr["trend_class"] = tr.apply(classify, axis=1)

    def _round_mean(s: pd.Series) -> float | None:
        valid = s.dropna()
        return round(float(valid.mean()), 4) if len(valid) > 0 else None

    by_region = {
        str(reg): {
            "mean_psi_w0": _round_mean(g["psi_w0"]),
            "mean_psi_w3": _round_mean(g["psi_w3"]),
            "mean_delta_psi": _round_mean(g["delta_psi"]),
            "mean_delta_naive": _round_mean(g["delta_naive"]),
            "mean_delta_pdet": _round_mean(g["delta_pdet"]),
            "mean_delta_canopy": _round_mean(g["delta_canopy"]),
            "n_comparable_pairs": int(g["has_comparable_waves"].sum()),
            "trend_counts": g["trend_class"].value_counts().to_dict(),
        }
        for reg, g in tr.groupby("region")
    }
    by_species = {
        str(sp): {
            "guild": str(g["guild"].iloc[0]),
            "conservation_weight": int(g["conservation_weight"].iloc[0]),
            "mean_psi_w0": _round_mean(g["psi_w0"]),
            "mean_psi_w3": _round_mean(g["psi_w3"]),
            "mean_delta_psi": _round_mean(g["delta_psi"]),
            "mean_delta_naive": _round_mean(g["delta_naive"]),
            "mean_delta_pdet": _round_mean(g["delta_pdet"]),
            "n_comparable_pairs": int(g["has_comparable_waves"].sum()),
            "n_genuine_loss_sites": int((g["trend_class"] == "likely_genuine_local_loss").sum()),
            "n_obs_failure_sites": int((g["trend_class"] == "possible_observation_failure").sum()),
            "n_insufficient_obs_sites": int((g["trend_class"] == "insufficient_observations").sum()),
        }
        for sp, g in tr.groupby("species_id")
    }

    summary = {
        "total_site_species_pairs": int(len(tr)),
        "comparable_wave_pairs": int(tr["has_comparable_waves"].sum()),
        "insufficient_observation_pairs": int((tr["has_comparable_waves"] == 0).sum()),
        "loss_risk_method": "heuristic_marginal_product_not_transition_prob",
        "overall_trend_counts": tr["trend_class"].value_counts().to_dict(),
        "by_region": by_region,
        "by_species": by_species,
    }
    return tr, summary
