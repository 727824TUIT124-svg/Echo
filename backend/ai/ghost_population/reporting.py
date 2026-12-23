"""Export helpers for BLIND_SITE_PREDICTIONS.csv, FIELD_VERIFICATION_PLAN.csv, and summary JSON."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from backend.utils.config import ROOT_DIR

EXP_GHOST_DIR = ROOT_DIR / "experiments" / "ghost_population"


def export_ghost_outputs(
    preds_u: pd.DataFrame,
    selected_sites: pd.DataFrame,
    summary: dict[str, Any],
    *,
    root_dir: Path = ROOT_DIR,
    exp_dir: Path = EXP_GHOST_DIR,
) -> dict[str, str]:
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Strictly separate BLIND predictions (no occupied column exposed!)
    blind_cols = [
        "site_id", "region", "species_id", "guild", "conservation_weight", "wave",
        "n_surveys", "n_informative", "n_missing_det", "n_zero_effort",
        "mean_active_min", "mean_effort_ratio", "mean_noise", "mean_obstruction", "mean_rain",
        "naive_det_rate", "mean_p_det", "p_detect_at_least_once",
        "psi_prior", "psi_corrected", "psi_spread_low", "psi_spread_high",
        "uncertainty_interval_method", "psi_entropy", "high_uncertainty",
    ]
    blind_df = (
        preds_u[~preds_u["is_cal"]][blind_cols]
        .sort_values(["site_id", "species_id", "wave"])
        .reset_index(drop=True)
    )
    blind_path = exp_dir / "BLIND_SITE_PREDICTIONS.csv"
    blind_df.to_csv(blind_path, index=False)

    plan_path = exp_dir / "FIELD_VERIFICATION_PLAN.csv"
    selected_sites.to_csv(plan_path, index=False)

    summary_path = exp_dir / "ghost_population_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "blind_predictions_csv": str(blind_path),
        "field_verification_plan_csv": str(plan_path),
        "summary_json": str(summary_path),
    }
