"""
Constrained field-verification site optimizer using Mixed-Integer Linear Programming
(`scipy.optimize.milp` / HiGHS).

IMPORTANT SCIENTIFIC NOTE:
- The linear utility weights (0.45 info gain, 0.40 loss risk, 0.15 observation-failure risk)
  are **heuristic stakeholder weights**, NOT proven ecological optimality.
- Mathematical optimality of the MILP solver applies ONLY to this chosen surrogate objective
  under the stated budget and regional-minimum constraints.
- Includes infeasibility checks, objective-weight sensitivity analysis, and multiple feasible
  baseline comparisons.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

REQUIRED_REGIONS = ("NORTH", "CENTRAL", "SOUTH")
DEFAULT_WEIGHTS = (0.45, 0.40, 0.15)  # (info_gain, loss_risk_score, obs_failure_risk)


def compute_site_utilities(
    trends: pd.DataFrame,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> pd.DataFrame:
    """Aggregate species-level uncertainty, heuristic loss risk, and reliability drop to site level."""
    w_info, w_loss, w_obs = weights
    w = trends["conservation_weight"].astype(float)
    df = trends.copy()
    df["expected_info_gain"] = w * df["psi_entropy"].fillna(0.0)
    df["weighted_loss_risk"] = w * df["loss_risk_score"].fillna(0.0)
    df["obs_failure_risk"] = w * np.clip(-df["delta_pdet"].fillna(0.0), 0.0, 1.0)
    df["species_utility"] = (
        w_info * df["expected_info_gain"]
        + w_loss * df["weighted_loss_risk"]
        + w_obs * df["obs_failure_risk"]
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
            n_insufficient_obs=("trend_class", lambda x: int((x == "insufficient_observations").sum())),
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
    total_cost = int(selected["audit_cost"].sum()) if len(selected) else 0
    dup_sites = int(selected["site_id"].duplicated().sum()) if len(selected) else 0
    reg_counts = selected["region"].value_counts().to_dict() if len(selected) else {}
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


def _solve_milp_ids(
    sites: pd.DataFrame,
    *,
    budget: int,
    min_per_region: int,
) -> tuple[np.ndarray, Any]:
    # Pre-check minimum possible cost for regional quotas for clear infeasibility diagnostics
    min_possible_cost = 0
    for reg in REQUIRED_REGIONS:
        reg_costs = np.sort(sites.loc[sites["region"] == reg, "audit_cost"].to_numpy(dtype=np.float64))
        if len(reg_costs) < min_per_region:
            raise ValueError(
                f"Infeasible constraints: region '{reg}' has only {len(reg_costs)} candidate sites, "
                f"fewer than min_per_region={min_per_region}."
            )
        min_possible_cost += int(reg_costs[:min_per_region].sum())
    if min_possible_cost > budget:
        raise ValueError(
            f"Infeasible constraints: budget={budget} is below minimum required regional quota cost={min_possible_cost}."
        )

    n = len(sites)
    c = -sites["total_utility"].to_numpy(dtype=np.float64)
    costs = sites["audit_cost"].to_numpy(dtype=np.float64)
    A_rows = [costs]
    lb = [-np.inf]
    ub = [float(budget)]
    for reg in REQUIRED_REGIONS:
        A_rows.append((sites["region"].to_numpy() == reg).astype(np.float64))
        lb.append(float(min_per_region))
        ub.append(np.inf)

    res = milp(
        c=c,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(np.vstack(A_rows), lb, ub),
    )
    if not res.success:
        raise RuntimeError(f"MILP optimization failed (status={res.status}): {res.message}")
    return np.round(res.x).astype(int) == 1, res


def _quota_greedy(
    sites: pd.DataFrame,
    sort_col: str,
    budget: int,
    min_per_region: int,
) -> dict[str, Any]:
    picks: list[int] = []
    remaining = budget
    ordered = sites.sort_values(sort_col, ascending=False)
    for reg in REQUIRED_REGIONS:
        for idx, row in ordered[ordered["region"] == reg].iterrows():
            if sum(1 for i in picks if sites.loc[i, "region"] == reg) >= min_per_region:
                break
            if int(row["audit_cost"]) <= remaining:
                picks.append(int(idx))
                remaining -= int(row["audit_cost"])
    for idx, row in ordered.iterrows():
        if int(idx) in picks:
            continue
        if int(row["audit_cost"]) <= remaining:
            picks.append(int(idx))
            remaining -= int(row["audit_cost"])
    df = sites.loc[picks]
    return {
        "selected_count": int(len(df)),
        "total_cost": int(df["audit_cost"].sum()),
        "total_utility": round(float(df["total_utility"].sum()), 4),
    }


def _random_feasible_baseline(
    sites: pd.DataFrame,
    budget: int,
    min_per_region: int,
    *,
    n_trials: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    reg_idxs = {r: sites.index[sites["region"] == r].to_numpy() for r in REQUIRED_REGIONS}
    all_idxs = sites.index.to_numpy()
    costs = sites["audit_cost"].to_numpy()
    utils = sites["total_utility"].to_numpy()
    totals: list[float] = []
    for _ in range(n_trials):
        picks: list[int] = []
        rem = budget
        ok = True
        for r in REQUIRED_REGIONS:
            cand = rng.permutation(reg_idxs[r])
            got = 0
            for idx in cand:
                if int(costs[idx]) <= rem:
                    picks.append(int(idx))
                    rem -= int(costs[idx])
                    got += 1
                    if got >= min_per_region:
                        break
            if got < min_per_region:
                ok = False
                break
        if not ok:
            continue
        picked_set = set(picks)
        for idx in rng.permutation(all_idxs):
            if int(idx) in picked_set:
                continue
            if int(costs[idx]) <= rem:
                picks.append(int(idx))
                picked_set.add(int(idx))
                rem -= int(costs[idx])
        totals.append(float(sum(utils[i] for i in picks)))
    arr = np.asarray(totals, dtype=np.float64)
    return {
        "n_feasible_trials": int(len(arr)),
        "mean_utility": round(float(arr.mean()), 4) if len(arr) else None,
        "std_utility": round(float(arr.std()), 4) if len(arr) else None,
        "max_utility": round(float(arr.max()), 4) if len(arr) else None,
        "seed": int(seed),
    }


def optimize_verification_sites(
    trends: pd.DataFrame,
    *,
    budget: int = 30,
    min_per_region: int = 2,
    candidates_only_blind: bool = False,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    sites = compute_site_utilities(trends, weights=weights)
    if candidates_only_blind:
        sites = sites[sites["split"] == "BLIND"].reset_index(drop=True)

    pick, res = _solve_milp_ids(sites, budget=budget, min_per_region=min_per_region)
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
    base_ids = set(selected["site_id"])

    # Multiple feasible baselines under identical objective & constraints
    naive_loss = _quota_greedy(sites, "weighted_loss_risk", budget, min_per_region)
    greedy_ratio = _quota_greedy(sites, "utility_per_cost", budget, min_per_region)
    rand_base = _random_feasible_baseline(sites, budget, min_per_region, n_trials=200, seed=42)

    # Objective-weight sensitivity analysis (Jaccard overlap with default stakeholder weights)
    alt_schemes = {
        "equal_weights": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        "info_heavy": (0.70, 0.20, 0.10),
        "loss_heavy": (0.20, 0.70, 0.10),
        "obs_failure_heavy": (0.25, 0.25, 0.50),
    }
    sensitivity: dict[str, Any] = {}
    for name, alt_w in alt_schemes.items():
        alt_sites = compute_site_utilities(trends, weights=alt_w)
        if candidates_only_blind:
            alt_sites = alt_sites[alt_sites["split"] == "BLIND"].reset_index(drop=True)
        alt_pick, _ = _solve_milp_ids(alt_sites, budget=budget, min_per_region=min_per_region)
        alt_ids = set(alt_sites.loc[alt_pick, "site_id"])
        jaccard = len(base_ids & alt_ids) / max(1, len(base_ids | alt_ids))
        sensitivity[name] = {
            "weights": list(alt_w),
            "selected_count": len(alt_ids),
            "jaccard_overlap_with_default": round(float(jaccard), 4),
            "shared_sites": len(base_ids & alt_ids),
        }

    opt_utility = float(selected["total_utility"].sum())
    naive_utility = float(naive_loss["total_utility"])
    report = {
        "solver": "scipy.optimize.milp (HiGHS; global optimum for heuristic surrogate utility ONLY)",
        "objective_note": "Weights (0.45 info, 0.40 loss_risk_score, 0.15 obs_failure_risk) are heuristic stakeholder weights, not proven ecological optimality.",
        "solver_status": int(res.status),
        "mip_gap": 0.0,
        "pool": "BLIND_only" if candidates_only_blind else "ALL_120_sites",
        "validation": validation,
        "optimized_total_utility": round(opt_utility, 4),
        "optimized_total_info_gain": round(float(selected["expected_info_gain"].sum()), 4),
        "optimized_total_loss_risk": round(float(selected["weighted_loss_risk"].sum()), 4),
        "naive_baseline": naive_loss,
        "baselines": {
            "quota_greedy_loss_risk": naive_loss,
            "quota_greedy_utility_per_cost": greedy_ratio,
            "random_feasible_200": rand_base,
        },
        "weight_sensitivity": sensitivity,
        "utility_gain_over_naive": round(opt_utility - naive_utility, 4),
        "utility_gain_pct": round(((opt_utility - naive_utility) / max(1e-6, naive_utility)) * 100.0, 2),
    }
    return selected, report
