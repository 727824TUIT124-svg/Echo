"""
Globally optimal constrained field-verification site optimizer using
Mixed-Integer Linear Programming (`scipy.optimize.milp`).

Mission constraints:
- Total audit cost <= 30 resource units
- At least 2 sites selected from EACH region: NORTH, CENTRAL, SOUTH
- No duplicate site selection (binary x_i in {0, 1})

Also includes an independent feasibility validator and a naive baseline comparison.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

REQUIRED_REGIONS = ("NORTH", "CENTRAL", "SOUTH")


def compute_site_utilities(trends: pd.DataFrame) -> pd.DataFrame:
    """Aggregate species-level uncertainty, genuine loss risk, and reliability drop to site level."""
    w = trends["conservation_weight"].astype(float)
    df = trends.copy()
    df["expected_info_gain"] = w * df["psi_entropy"]
    df["weighted_loss_risk"] = w * df["loss_probability"]
    df["obs_failure_risk"] = w * np.clip(-df["delta_pdet"], 0.0, 1.0)
    df["species_utility"] = (
        0.45 * df["expected_info_gain"]
        + 0.40 * df["weighted_loss_risk"]
        + 0.15 * df["obs_failure_risk"]
    )

    site_df = (
        df.groupby("site_id", as_index=False)
        .agg(
            region=("region", "first"),
            split=("split", "first"),
            audit_cost=("audit_cost", "first"),
            expected_info_gain=("expected_info_gain", "sum"),
            weighted_loss_risk=("weighted_loss_risk", "sum"),
            obs_failure_risk=("obs_failure_risk", "sum"),
            total_utility=("species_utility", "sum"),
            n_likely_losses=("trend_class", lambda x: int((x == "likely_genuine_local_loss").sum())),
            n_habitat_declines=("trend_class", lambda x: int((x == "habitat_associated_decline").sum())),
            n_obs_failures=("trend_class", lambda x: int((x == "possible_observation_failure").sum())),
            n_high_uncertainty=("high_uncertainty", "sum"),
            mean_psi_w3=("psi_w3", "mean"),
        )
        .sort_values("site_id")
        .reset_index(drop=True)
    )
    site_df["utility_per_cost"] = site_df["total_utility"] / np.maximum(1.0, site_df["audit_cost"])
    return site_df


def validate_verification_plan(
    selected: pd.DataFrame,
    budget: int = 30,
    min_per_region: int = 2,
) -> dict[str, Any]:
    total_cost = int(selected["audit_cost"].sum())
    dup_sites = int(selected["site_id"].duplicated().sum())
    reg_counts = selected["region"].value_counts().to_dict()
    region_ok = all(reg_counts.get(r, 0) >= min_per_region for r in REQUIRED_REGIONS)
    feasible = (total_cost <= budget) and (dup_sites == 0) and region_ok
    return {
        "feasible": feasible,
        "total_cost": total_cost,
        "budget": budget,
        "budget_remaining": budget - total_cost,
        "selected_count": int(len(selected)),
        "duplicate_sites": dup_sites,
        "region_counts": {r: int(reg_counts.get(r, 0)) for r in REQUIRED_REGIONS},
        "all_regions_meet_min": region_ok,
    }


def optimize_verification_sites(
    trends: pd.DataFrame,
    *,
    budget: int = 30,
    min_per_region: int = 2,
    candidates_only_blind: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    sites = compute_site_utilities(trends)
    if candidates_only_blind:
        sites = sites[sites["split"] == "BLIND"].reset_index(drop=True)

    n = len(sites)
    c = -sites["total_utility"].to_numpy(dtype=np.float64)  # minimize -utility
    costs = sites["audit_cost"].to_numpy(dtype=np.float64)

    A_rows = [costs]
    lb = [-np.inf]
    ub = [float(budget)]

    for reg in REQUIRED_REGIONS:
        row = (sites["region"].to_numpy() == reg).astype(np.float64)
        A_rows.append(row)
        lb.append(float(min_per_region))
        ub.append(np.inf)

    A = np.vstack(A_rows)
    res = milp(
        c=c,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(A, lb, ub),
    )
    if not res.success:
        raise RuntimeError(f"MILP optimization failed: {res.message}")

    pick = np.round(res.x).astype(int) == 1
    selected = sites[pick].sort_values(["region", "utility_per_cost"], ascending=[True, False]).reset_index(drop=True)
    selected["selection_reason"] = selected.apply(
        lambda r: (
            f"utility={r['total_utility']:.2f} (info={r['expected_info_gain']:.2f}, "
            f"loss_risk={r['weighted_loss_risk']:.2f}, obs_risk={r['obs_failure_risk']:.2f}) "
            f"at cost={int(r['audit_cost'])}"
        ),
        axis=1,
    )
    validation = validate_verification_plan(selected, budget=budget, min_per_region=min_per_region)

    # Naive baseline: pick top-loss sites greedily with regional minimum (ignoring cost efficiency & info gain)
    naive_picks: list[int] = []
    remaining_budget = budget
    by_loss = sites.sort_values("weighted_loss_risk", ascending=False)
    for reg in REQUIRED_REGIONS:
        for idx, row in by_loss[by_loss["region"] == reg].iterrows():
            if len([i for i in naive_picks if sites.loc[i, "region"] == reg]) >= min_per_region:
                break
            if row["audit_cost"] <= remaining_budget:
                naive_picks.append(idx)
                remaining_budget -= int(row["audit_cost"])
    for idx, row in by_loss.iterrows():
        if idx in naive_picks:
            continue
        if row["audit_cost"] <= remaining_budget:
            naive_picks.append(idx)
            remaining_budget -= int(row["audit_cost"])
    naive_df = sites.loc[naive_picks]
    naive_utility = float(naive_df["total_utility"].sum())
    opt_utility = float(selected["total_utility"].sum())

    report = {
        "solver": "scipy.optimize.milp (exact global optimum)",
        "pool": "BLIND_only" if candidates_only_blind else "ALL_120_sites",
        "validation": validation,
        "optimized_total_utility": round(opt_utility, 4),
        "optimized_total_info_gain": round(float(selected["expected_info_gain"].sum()), 4),
        "optimized_total_loss_risk": round(float(selected["weighted_loss_risk"].sum()), 4),
        "naive_baseline": {
            "selected_count": int(len(naive_df)),
            "total_cost": int(naive_df["audit_cost"].sum()),
            "total_utility": round(naive_utility, 4),
        },
        "utility_gain_over_naive": round(opt_utility - naive_utility, 4),
        "utility_gain_pct": round(((opt_utility - naive_utility) / max(1e-6, naive_utility)) * 100.0, 2),
    }
    return selected, report
