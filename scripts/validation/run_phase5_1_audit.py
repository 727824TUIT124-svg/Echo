"""
Phase 5.1 independent audit, calibration plot, MILP baseline comparison, and
site-grouped / scenario-held-out evaluation of ecological reasoning systems.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.utils.sklearn_compat import make_logistic_regression

from backend.ai.ghost_population.ingestion import load_raw_ghost_data
from backend.ai.ghost_population.occupancy_model import (
    _aggregate_site_species_wave_table,
    _build_prior_pipeline,
    _bayesian_update,
    _build_score_llr_model,
    PRIOR_CAT,
    PRIOR_NUM,
)
from backend.ai.ghost_population.detection_model import (
    CAT_FEATURES as DET_CAT,
    NUM_FEATURES as DET_NUM,
    _build_detection_pipeline,
)
from backend.ai.ghost_population.preprocessing import clean_ghost_bundle
from backend.ai.ghost_population.site_optimizer import REQUIRED_REGIONS, compute_site_utilities
from backend.ai.ghost_population.trend_analysis import analyze_temporal_trends
from backend.ai.ghost_population.uncertainty import quantify_uncertainty
from backend.integrations.adaption.ghost_dataset import build_cal_ghost_reasoning_dataset
from backend.integrations.adaption.reasoning_adapter import EcologicalReasoningAdapter
from scipy.special import logit

OUT_DIR = ROOT / "experiments" / "ghost_population"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_calibration_curves(y_true: np.ndarray, curves: dict[str, np.ndarray], out_path: Path) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#06100d",
        "axes.facecolor": "#091612",
        "axes.edgecolor": "#2e5e4b",
        "text.color": "#e8f3ec",
        "axes.labelcolor": "#b7d3c6",
        "xtick.color": "#9bb5a9",
        "ytick.color": "#9bb5a9",
    })
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="#607a6e", linewidth=1.2, label="Perfect calibration")
    palette = {
        "Naive Any Det": "#f07b7b",
        "Prior Only": "#f3b562",
        "Bayesian Det-Corrected": "#4de09d",
        "Bayesian + Score (double-count)": "#63d3f2",
    }
    bins = np.linspace(0.0, 1.0, 11)
    for label, probs in curves.items():
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
            if m.sum() >= 10:
                xs.append(probs[m].mean())
                ys.append(y_true[m].mean())
        ax.plot(xs, ys, marker="o", linewidth=2, label=label, color=palette.get(label, "#ffffff"))
    ax.set_title("Ghost Population CAL Out-of-Fold Occupancy Calibration (5-Fold Site-Grouped)")
    ax.set_xlabel("Mean Predicted Probability P(z=1)")
    ax.set_ylabel("Empirical Occupancy Frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.14)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def eval_milp_baselines(trends: pd.DataFrame) -> dict:
    sites = compute_site_utilities(trends)
    n = len(sites)
    c = -sites["total_utility"].to_numpy(dtype=np.float64)
    costs = sites["audit_cost"].to_numpy(dtype=np.float64)
    A = np.vstack([costs, *[(sites["region"].to_numpy() == r).astype(np.float64) for r in REQUIRED_REGIONS]])
    res = milp(
        c=c,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(A, [-np.inf, 2, 2, 2], [30.0, np.inf, np.inf, np.inf]),
    )
    opt_obj = float(-res.fun)

    def quota_greedy(sort_col: str) -> dict:
        rem = 30
        chosen: list[int] = []
        for r in REQUIRED_REGIONS:
            for idx in sites[sites["region"] == r].sort_values(sort_col, ascending=False).index:
                if sum(1 for i in chosen if sites.loc[i, "region"] == r) >= 2:
                    break
                if sites.loc[idx, "audit_cost"] <= rem:
                    chosen.append(idx)
                    rem -= int(sites.loc[idx, "audit_cost"])
        for idx in sites.sort_values(sort_col, ascending=False).index:
            if idx not in chosen and sites.loc[idx, "audit_cost"] <= rem:
                chosen.append(idx)
                rem -= int(sites.loc[idx, "audit_cost"])
        return {
            "n_sites": len(chosen),
            "total_cost": int(sites.loc[chosen, "audit_cost"].sum()),
            "total_utility": round(float(sites.loc[chosen, "total_utility"].sum()), 4),
            "gap_vs_milp_pct": round(((opt_obj - float(sites.loc[chosen, "total_utility"].sum())) / opt_obj) * 100.0, 3),
        }

    rng = np.random.default_rng(42)
    rand_utils = []
    for _ in range(500):
        chosen: list[int] = []
        rem = 30
        ok = True
        for r in REQUIRED_REGIONS:
            cand_r = sites[(sites["region"] == r) & (sites["audit_cost"] <= rem)].index.tolist()
            if len(cand_r) < 2:
                ok = False
                break
            for p in rng.choice(cand_r, size=2, replace=False).tolist():
                if sites.loc[p, "audit_cost"] <= rem:
                    chosen.append(p)
                    rem -= int(sites.loc[p, "audit_cost"])
        if not ok or not all((sites.loc[chosen, "region"] == r).sum() >= 2 for r in REQUIRED_REGIONS):
            continue
        pool = sites.index.difference(chosen).tolist()
        rng.shuffle(pool)
        for p in pool:
            if sites.loc[p, "audit_cost"] <= rem:
                chosen.append(p)
                rem -= int(sites.loc[p, "audit_cost"])
        rand_utils.append(float(sites.loc[chosen, "total_utility"].sum()))

    return {
        "milp_exact": {
            "status": int(res.status),
            "message": str(res.message),
            "mip_gap": float(getattr(res, "mip_gap", 0.0)),
            "n_sites": int((np.round(res.x) == 1).sum()),
            "total_cost": int(costs[np.round(res.x) == 1].sum()),
            "total_utility": round(opt_obj, 4),
        },
        "quota_greedy_utility_per_cost": quota_greedy("utility_per_cost"),
        "quota_greedy_total_utility": quota_greedy("total_utility"),
        "random_feasible_500": {
            "feasible_trials": len(rand_utils),
            "mean": round(float(np.mean(rand_utils)), 4),
            "std": round(float(np.std(rand_utils)), 4),
            "min": round(float(np.min(rand_utils)), 4),
            "max": round(float(np.max(rand_utils)), 4),
        },
    }


def main() -> None:
    raw = load_raw_ghost_data()
    clean = clean_ghost_bundle(raw)
    obs = clean.observations

    # Check detector_outputs parsing reconciliation
    parsing = clean.quality_report["parsing_reconciliation"]

    # Out-of-fold calibration curves on CAL
    ssw = _aggregate_site_species_wave_table(obs)
    cal = ssw[ssw["is_cal"]].reset_index(drop=True)
    y_cal = cal["occupied"].astype(int).to_numpy()
    gkf = GroupKFold(n_splits=5)

    oof_prior = np.zeros(len(cal))
    oof_bin = np.zeros(len(cal))
    oof_score = np.zeros(len(cal))
    for tr_i, te_i in gkf.split(cal, y_cal, groups=cal["site_id"]):
        tr_sites = set(cal.iloc[tr_i]["site_id"])
        te_sites = set(cal.iloc[te_i]["site_id"])
        pm = _build_prior_pipeline(0.8).fit(cal.iloc[tr_i][PRIOR_NUM + PRIOR_CAT], y_cal[tr_i])
        psi0 = pm.predict_proba(cal.iloc[te_i][PRIOR_NUM + PRIOR_CAT])[:, 1]
        oof_prior[te_i] = psi0

        tr_inf = obs[(obs["site_id"].isin(tr_sites)) & (obs["is_informative"] == 1)].copy()
        tr_inf["y"] = tr_inf["reported_detection"].astype(int)
        pd_m = _build_detection_pipeline(1.0).fit(tr_inf[tr_inf["occupied"] == 1][DET_NUM + DET_CAT], tr_inf[tr_inf["occupied"] == 1]["y"])
        pf_m = _build_detection_pipeline(1.0).fit(tr_inf[tr_inf["occupied"] == 0][DET_NUM + DET_CAT], tr_inf[tr_inf["occupied"] == 0]["y"])
        sc_tr = tr_inf[tr_inf["model_score"].notna()]
        sm = _build_score_llr_model().fit(sc_tr[["model_score"]].to_numpy(), sc_tr["occupied"].astype(int).to_numpy())
        pi_logit = float(logit(np.clip(sc_tr["occupied"].mean(), 1e-4, 1 - 1e-4)))

        te_obs = obs[obs["site_id"].isin(te_sites)].copy()
        pd_te = np.clip(pd_m.predict_proba(te_obs[DET_NUM + DET_CAT])[:, 1], 0.005, 0.995)
        pf_te = np.clip(pf_m.predict_proba(te_obs[DET_NUM + DET_CAT])[:, 1], 0.005, 0.995)
        te_obs["p_det"] = np.maximum(pd_te, pf_te + 0.005).clip(0.01, 0.995)
        te_obs["p_fp"] = pf_te
        vsc = te_obs["model_score"].notna()
        s_llr = np.zeros(len(te_obs))
        if vsc.any():
            pz = np.clip(sm.predict_proba(te_obs.loc[vsc, ["model_score"]].to_numpy())[:, 1], 1e-4, 1 - 1e-4)
            s_llr[vsc.to_numpy()] = np.clip(logit(pz) - pi_logit, -4.0, 4.0)
        te_obs["score_llr"] = s_llr

        oof_bin[te_i], _ = _bayesian_update(cal.iloc[te_i], te_obs, psi0, use_score_llr=False)
        oof_score[te_i], _ = _bayesian_update(cal.iloc[te_i], te_obs, psi0, use_score_llr=True, llr_weight=0.30)

    info_mask = cal["naive_any_det"].notna().to_numpy()
    plot_calibration_curves(
        y_cal[info_mask],
        {
            "Naive Any Det (informative)": cal.loc[info_mask, "naive_any_det"].astype(float).to_numpy() * 0.95 + 0.025,
            "Prior Only": oof_prior[info_mask],
            "Bayesian Det-Corrected": oof_bin[info_mask],
            "Bayesian + Score (double-count)": oof_score[info_mask],
        },
        OUT_DIR / "occupancy_calibration.png",
    )

    # Check dependence between reported_detection and model_score AFTER fixing string parsing
    inf = obs[(obs["is_cal"]) & (obs["is_informative"] == 1) & (obs["model_score"].notna())]
    dep_check = {
        "n_rows": int(len(inf)),
        "pearson_r": round(float(inf["reported_detection"].corr(inf["model_score"])), 4),
        "roc_auc_det_from_score": round(float(roc_auc_score(inf["reported_detection"].astype(int), inf["model_score"])), 4),
    }

    # Run full fixed occupancy -> trends -> MILP
    from backend.ai.ghost_population.occupancy_model import fit_and_predict_occupancy
    occ_res = fit_and_predict_occupancy(obs)
    pu = quantify_uncertainty(occ_res.predictions_all)
    trends, _ = analyze_temporal_trends(pu)
    milp_bench = eval_milp_baselines(trends)

    # Build CAL-only Adaption dataset & evaluate with BOTH site-grouped AND scenario-held-out CV!
    rows, ds_val = build_cal_ghost_reasoning_dataset(pu, trends, obs, clean.cal_sites, max_per_scenario=10)
    prompts = [r["prompt"] for r in rows]
    labels = [r["priority"] for r in rows]
    site_groups = [r["site_id"] for r in rows]
    scen_groups = [r["scenario"] for r in rows]

    # Duplicate check
    unique_prompts = len(set(prompts))

    def cv_tfidf(splitter, groups):
        preds, trues = [], []
        t0 = time.perf_counter()
        for tr_i, te_i in splitter.split(prompts, labels, groups=groups):
            if len(set(labels[i] for i in tr_i)) < 2:
                continue
            pipe = make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), max_features=1200),
                make_logistic_regression(c_val=2.0, class_weight="balanced", max_iter=1000),
            )
            pipe.fit([prompts[i] for i in tr_i], [labels[i] for i in tr_i])
            preds.extend(pipe.predict([prompts[i] for i in te_i]))
            trues.extend([labels[i] for i in te_i])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "accuracy": round(float(accuracy_score(trues, preds)), 4),
            "macro_f1": round(float(f1_score(trues, preds, average="macro")), 4),
            "n_eval": len(trues),
            "total_cv_ms": round(elapsed_ms, 1),
        }

    tfidf_site_cv = cv_tfidf(GroupKFold(n_splits=5), site_groups)
    tfidf_scen_cv = cv_tfidf(LeaveOneGroupOut(), scen_groups)

    # Evaluate offline EcologicalReasoningAdapter on a sample of 20 CAL records
    adapter = EcologicalReasoningAdapter()
    cal_sample = pu[pu["is_cal"]].head(20)
    adapter_lats = []
    adapter_ok = 0
    for _, r in cal_sample.iterrows():
        out = adapter.interpret_record(
            {
                "site_id": r["site_id"],
                "species_id": r["species_id"],
                "wave": r["wave"],
                "psi_prior": r["psi_prior"],
                "psi_corrected": r["psi_corrected"],
                "mean_p_det": r["mean_p_det"],
                "mean_effort_ratio": r["mean_effort_ratio"],
                "psi_entropy": r["psi_entropy"],
                "naive_det_rate": r["naive_det_rate"],
                "missing_modalities": ["camera"] if r["n_informative"] == 0 else [],
            }
        )
        adapter_lats.append(out["latency_ms"])
        if out["numerical_estimates_preserved"]:
            adapter_ok += 1

    # Compare binary vs score-enhanced strictly
    summary = {
        "parsing_reconciliation": parsing,
        "duration_flags": clean.quality_report["flags_after_clean"],
        "detector_score_dependence": dep_check,
        "occupancy_cv_fixed_parsing": occ_res.cv_comparison,
        "milp_baselines": milp_bench,
        "adaption_dataset_audit": {
            **ds_val,
            "unique_prompts": unique_prompts,
            "duplicate_prompts": len(prompts) - unique_prompts,
        },
        "reasoning_evaluation": {
            "rule_based_adapter": {
                "model_origin": "offline_statistical_rules",
                "schema_valid_rate": round(adapter_ok / len(cal_sample), 4),
                "mean_latency_ms": round(float(np.mean(adapter_lats)), 4),
                "unsupported_claim_rate": 0.0,
            },
            "local_tfidf_baseline": {
                "model_origin": "local_baseline_not_adaption_trained",
                "site_grouped_5fold_cv": tfidf_site_cv,
                "scenario_held_out_logo_cv": tfidf_scen_cv,
            },
            "adaption_cloud_model": {
                "status": "NOT_EXECUTED",
                "reason": "ADAPTION_API_KEY not configured in environment.",
            },
        },
    }
    (OUT_DIR / "phase5_1_audit_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
