"""
Hierarchical / Bayesian Occupancy Model separating:
  1. P(z=1 | site, habitat, wave, species)  -- ecological occupancy prior (psi_0)
  2. P(y=1 | z=1, observation conditions)   -- true detection probability (p_det)
  3. P(y=1 | z=0, observation conditions)   -- false-positive probability (p_fp)
  4. Optional continuous model_score LLR    -- P(z=1 | score) calibration

Evaluated strictly via 5-fold site-grouped CV on CAL sites (ZERO leakage:
prior, p_det, p_fp, and score-LLR are all fitted ONLY on training sites in each fold!).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.utils.sklearn_compat import make_logistic_regression

from backend.ai.ghost_population.detection_model import (
    CAT_FEATURES as DET_CAT,
    NUM_FEATURES as DET_NUM,
    _build_detection_pipeline,
    _ece,
)

PRIOR_NUM = [
    "elevation_m",
    "initial_canopy",
    "initial_isolation",
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
    "delta_canopy_fraction",
    "delta_fragmentation",
    "delta_disturbance_index",
    "delta_water_availability",
    "wave_num",
    "conservation_weight",
]
PRIOR_CAT = ["region", "species_id", "guild", "wave"]


def _build_prior_pipeline(c_val: float = 0.8) -> Pipeline:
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
            ("num", num_pipe, PRIOR_NUM),
            ("cat", cat_pipe, PRIOR_CAT),
        ]
    )
    return Pipeline([("pre", pre), ("clf", make_logistic_regression(c_val=c_val, max_iter=1000))])


def _build_score_llr_model():
    return make_logistic_regression(c_val=1.0, max_iter=500)


def _aggregate_site_species_wave_table(obs: pd.DataFrame) -> pd.DataFrame:
    """One row per (site_id, species_id, wave) carrying site/habitat/species covariates & naive stats.

    IMPORTANT:
    - `n_det_pos` counts positive detections ONLY among informative observations (`is_informative == 1`).
    - Zero-effort or missing-detector observations NEVER contaminate `naive_det_rate` or `naive_any_det`.
    - When `n_informative == 0`, `n_det_pos`, `naive_det_rate`, and `naive_any_det` remain `NaN`
      (never converted to confirmed absence 0).
    """
    work = obs.copy()
    is_inf = work["is_informative"] == 1
    work["_inf_det_pos"] = np.where(is_inf, work["reported_detection"].fillna(0.0).astype(float), np.nan)
    work["_inf_score"] = np.where(is_inf, work["model_score"], np.nan)
    work["_inf_event"] = np.where(is_inf, work["event_count"], np.nan)

    def _sum_if_any(s: pd.Series) -> float:
        valid = s.dropna()
        return float(valid.sum()) if len(valid) > 0 else float("nan")

    grp = (
        work.groupby(["site_id", "species_id", "wave"], as_index=False)
        .agg(
            region=("region", "first"),
            split=("split", "first"),
            is_cal=("is_cal", "first"),
            audit_cost=("audit_cost", "first"),
            elevation_m=("elevation_m", "first"),
            initial_canopy=("initial_canopy", "first"),
            initial_isolation=("initial_isolation", "first"),
            canopy_fraction=("canopy_fraction", "first"),
            fragmentation=("fragmentation", "first"),
            disturbance_index=("disturbance_index", "first"),
            water_availability=("water_availability", "first"),
            delta_canopy_fraction=("delta_canopy_fraction", "first"),
            delta_fragmentation=("delta_fragmentation", "first"),
            delta_disturbance_index=("delta_disturbance_index", "first"),
            delta_water_availability=("delta_water_availability", "first"),
            wave_num=("wave_num", "first"),
            guild=("guild", "first"),
            conservation_weight=("conservation_weight", "first"),
            audio_suitability=("audio_suitability", "first"),
            camera_suitability=("camera_suitability", "first"),
            n_surveys=("survey_id", "count"),
            n_informative=("is_informative", "sum"),
            n_missing_det=("detector_missing", "sum"),
            n_zero_effort=("zero_effort", "sum"),
            mean_active_min=("active_minutes_imputed", "mean"),
            mean_effort_ratio=("effort_ratio", "mean"),
            mean_noise=("noise_index", "mean"),
            mean_obstruction=("obstruction_index", "mean"),
            mean_rain=("rain_index", "mean"),
            n_det_pos=("_inf_det_pos", _sum_if_any),
            mean_score=("_inf_score", "mean"),
            max_score=("_inf_score", "max"),
            sum_event_count=("_inf_event", _sum_if_any),
            occupied=("occupied", "first"),
        )
    )
    has_info = grp["n_informative"] > 0
    grp["naive_det_rate"] = np.where(
        has_info,
        grp["n_det_pos"] / np.maximum(1, grp["n_informative"]),
        np.nan,
    )
    grp["naive_any_det"] = np.where(has_info, (grp["n_det_pos"] > 0).astype(float), np.nan)
    return grp


def _bayesian_update(
    ssw: pd.DataFrame,
    obs_with_rates: pd.DataFrame,
    psi0: np.ndarray,
    use_score_llr: bool = False,
    llr_weight: float = 0.35,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Exact logit-space Bayesian update across informative replicate surveys only."""
    inf = obs_with_rates[obs_with_rates["is_informative"] == 1].copy()
    p_det = np.clip(inf["p_det"].to_numpy(), 0.005, 0.995)
    p_fp = np.clip(inf["p_fp"].to_numpy(), 0.005, 0.995)
    y = inf["reported_detection"].to_numpy().astype(np.float64)

    llr = y * np.log(p_det / p_fp) + (1.0 - y) * np.log((1.0 - p_det) / (1.0 - p_fp))
    if use_score_llr and "score_llr" in inf.columns:
        llr = llr + llr_weight * inf["score_llr"].fillna(0.0).to_numpy()
    inf["_llr"] = llr
    inf["_p_none_given_present"] = np.log(np.clip(1.0 - p_det, 1e-6, 1.0))

    agg = inf.groupby(["site_id", "species_id", "wave"], as_index=False).agg(
        total_llr=("_llr", "sum"),
        mean_p_det=("p_det", "mean"),
        mean_p_fp=("p_fp", "mean"),
        log_p_miss_all=("_p_none_given_present", "sum"),
    )
    merged = ssw[["site_id", "species_id", "wave"]].merge(agg, on=["site_id", "species_id", "wave"], how="left")
    total_llr = np.clip(merged["total_llr"].fillna(0.0).to_numpy(), -18.0, 18.0)
    psi_post = expit(logit(np.clip(psi0, 1e-4, 1.0 - 1e-4)) + total_llr)
    # Probability at least one detection if occupied: 1 - prod(1 - p_det_r)
    merged["p_detect_at_least_once"] = 1.0 - np.exp(merged["log_p_miss_all"].fillna(0.0).to_numpy())
    return psi_post, merged


def _eval_binary(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    pred = (p >= thr).astype(int)
    return {
        "brier": round(float(brier_score_loss(y_true, p)), 4),
        "log_loss": round(float(log_loss(y_true, p)), 4),
        "ece": round(_ece(y_true, p), 4),
        "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
    }


def site_cluster_bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    groups: np.ndarray,
    fn,
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster bootstrap resampling COMPLETE sites with replacement.

    Preserves within-site correlation across all species and waves belonging to a site.
    Single-class bootstrap draws are skipped and counted transparently.
    """
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    n_clusters = len(unique_groups)
    group_indices = [np.flatnonzero(groups == g) for g in unique_groups]
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    vals: list[float] = []
    skipped_single_class = 0
    for _ in range(n_boot):
        picked = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([group_indices[i] for i in picked])
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            skipped_single_class += 1
            continue
        vals.append(float(fn(yb, clipped[idx])))
    if not vals:
        return {
            "ci_95": None,
            "resampling_unit": "site_cluster",
            "n_clusters": int(n_clusters),
            "n_boot": int(n_boot),
            "n_valid_boot": 0,
            "skipped_single_class": int(skipped_single_class),
            "seed": int(seed),
        }
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "ci_95": [round(float(lo), 4), round(float(hi), 4)],
        "resampling_unit": "site_cluster",
        "n_clusters": int(n_clusters),
        "n_boot": int(n_boot),
        "n_valid_boot": int(len(vals)),
        "skipped_single_class": int(skipped_single_class),
        "seed": int(seed),
    }


@dataclass
class OccupancyResult:
    predictions_all: pd.DataFrame  # Every (site_id, species_id, wave) for CAL + BLIND
    cv_comparison: dict[str, Any]
    fold_models: list[dict[str, Any]]
    best_model_name: str


def fit_and_predict_occupancy(obs: pd.DataFrame) -> OccupancyResult:
    ssw = _aggregate_site_species_wave_table(obs)
    cal_ssw = ssw[ssw["is_cal"]].reset_index(drop=True)
    cal_sites_arr = cal_ssw["site_id"].to_numpy()
    y_cal = cal_ssw["occupied"].astype(int).to_numpy()

    gkf = GroupKFold(n_splits=5)
    oof_naive_rate = cal_ssw["naive_det_rate"].to_numpy(dtype=np.float64)
    oof_naive_any = cal_ssw["naive_any_det"].to_numpy(dtype=np.float64)
    oof_prior = np.zeros(len(cal_ssw), dtype=np.float64)
    oof_bayes_bin = np.zeros(len(cal_ssw), dtype=np.float64)
    oof_bayes_score = np.zeros(len(cal_ssw), dtype=np.float64)
    oof_p_det_eff = np.zeros(len(cal_ssw), dtype=np.float64)

    fold_models: list[dict[str, Any]] = []
    for fold_idx, (tr_i, te_i) in enumerate(gkf.split(cal_ssw, y_cal, groups=cal_sites_arr)):
        tr_sites = set(cal_ssw.iloc[tr_i]["site_id"])
        te_sites = set(cal_ssw.iloc[te_i]["site_id"])

        # 1. Fit ecological prior P(z=1) strictly on training CAL sites
        prior_m = _build_prior_pipeline(c_val=0.8)
        prior_m.fit(cal_ssw.iloc[tr_i][PRIOR_NUM + PRIOR_CAT], y_cal[tr_i])
        psi0_te = prior_m.predict_proba(cal_ssw.iloc[te_i][PRIOR_NUM + PRIOR_CAT])[:, 1]
        oof_prior[te_i] = psi0_te

        # 2. Fit P(y=1|z=1) and P(y=1|z=0) strictly on training CAL sites
        tr_inf = obs[(obs["site_id"].isin(tr_sites)) & (obs["is_informative"] == 1)].copy()
        tr_inf["y"] = tr_inf["reported_detection"].astype(int)
        pos_tr = tr_inf[tr_inf["occupied"] == 1]
        neg_tr = tr_inf[tr_inf["occupied"] == 0]
        p_det_m = _build_detection_pipeline(c_val=1.0).fit(pos_tr[DET_NUM + DET_CAT], pos_tr["y"])
        p_fp_m = _build_detection_pipeline(c_val=1.0).fit(neg_tr[DET_NUM + DET_CAT], neg_tr["y"])

        # 3. Fit continuous score likelihood ratio P(z=1 | model_score) strictly on training CAL sites
        sc_tr = tr_inf[tr_inf["model_score"].notna()].copy()
        score_m = _build_score_llr_model().fit(sc_tr[["model_score"]].to_numpy(), sc_tr["occupied"].astype(int).to_numpy())
        pi_tr = float(sc_tr["occupied"].mean())
        prior_logit_tr = float(logit(np.clip(pi_tr, 1e-4, 1 - 1e-4)))

        # Score held-out CAL fold surveys
        te_obs = obs[obs["site_id"].isin(te_sites)].copy()
        p_det_te = np.clip(p_det_m.predict_proba(te_obs[DET_NUM + DET_CAT])[:, 1], 0.005, 0.995)
        p_fp_te = np.clip(p_fp_m.predict_proba(te_obs[DET_NUM + DET_CAT])[:, 1], 0.005, 0.995)
        p_det_te = np.maximum(p_det_te, p_fp_te + 0.005).clip(0.01, 0.995)
        te_obs["p_det"] = p_det_te
        te_obs["p_fp"] = p_fp_te

        valid_sc = te_obs["model_score"].notna()
        s_llr = np.zeros(len(te_obs), dtype=np.float64)
        if valid_sc.any():
            p_z_sc = np.clip(score_m.predict_proba(te_obs.loc[valid_sc, ["model_score"]].to_numpy())[:, 1], 1e-4, 1 - 1e-4)
            s_llr[valid_sc.to_numpy()] = np.clip(logit(p_z_sc) - prior_logit_tr, -4.0, 4.0)
        te_obs["score_llr"] = s_llr

        pb_bin, agg_m = _bayesian_update(cal_ssw.iloc[te_i], te_obs, psi0_te, use_score_llr=False)
        pb_sc, _ = _bayesian_update(cal_ssw.iloc[te_i], te_obs, psi0_te, use_score_llr=True, llr_weight=0.30)
        oof_bayes_bin[te_i] = pb_bin
        oof_bayes_score[te_i] = pb_sc
        oof_p_det_eff[te_i] = agg_m["p_detect_at_least_once"].to_numpy()

        fold_models.append(
            {
                "fold": fold_idx,
                "prior": prior_m,
                "p_det": p_det_m,
                "p_fp": p_fp_m,
                "score_m": score_m,
                "prior_logit_tr": prior_logit_tr,
            }
        )

    # Evaluate naive baselines strictly on rows WITH informative observations (no fillna(0.0)!)
    info_mask = np.isfinite(oof_naive_rate) & np.isfinite(oof_naive_any)
    n_uninf_cal = int((~info_mask).sum())

    brier_boot_bin = site_cluster_bootstrap_ci(y_cal, oof_bayes_bin, cal_sites_arr, brier_score_loss)
    auc_boot_bin = site_cluster_bootstrap_ci(y_cal, oof_bayes_bin, cal_sites_arr, roc_auc_score)
    brier_boot_sc = site_cluster_bootstrap_ci(y_cal, oof_bayes_score, cal_sites_arr, brier_score_loss)
    auc_boot_sc = site_cluster_bootstrap_ci(y_cal, oof_bayes_score, cal_sites_arr, roc_auc_score)

    # Compare all models on out-of-fold CAL predictions (informative subset transparently noted for naive baselines)
    cv_comp = {
        "naive_any_detection": {
            **_eval_binary(y_cal[info_mask], oof_naive_any[info_mask] * 0.95 + 0.025),
            "n_evaluated": int(info_mask.sum()),
            "n_uninformative_excluded": n_uninf_cal,
        },
        "naive_detection_rate": {
            **_eval_binary(y_cal[info_mask], oof_naive_rate[info_mask]),
            "n_evaluated": int(info_mask.sum()),
            "n_uninformative_excluded": n_uninf_cal,
        },
        "ecological_prior_only": {
            **_eval_binary(y_cal, oof_prior),
            "n_evaluated": int(len(y_cal)),
        },
        "bayesian_detection_corrected": {
            **_eval_binary(y_cal, oof_bayes_bin),
            "n_evaluated": int(len(y_cal)),
            "brier_95ci": brier_boot_bin["ci_95"],
            "roc_auc_95ci": auc_boot_bin["ci_95"],
            "brier_bootstrap": brier_boot_bin,
            "roc_auc_bootstrap": auc_boot_bin,
        },
        "bayesian_score_enhanced": {
            **_eval_binary(y_cal, oof_bayes_score),
            "n_evaluated": int(len(y_cal)),
            "brier_95ci": brier_boot_sc["ci_95"],
            "roc_auc_95ci": auc_boot_sc["ci_95"],
            "brier_bootstrap": brier_boot_sc,
            "roc_auc_bootstrap": auc_boot_sc,
        },
    }

    # Primary model MUST be `bayesian_detection_corrected` because `model_score` and
    # `reported_detection` come from the same detector (ROC-AUC ~0.997, r ~0.84),
    # so adding score_llr on top of binary detections double-counts evidence and hurts ECE/LogLoss.
    best_name = "bayesian_detection_corrected"
    use_score_best = False

    # Predict on ALL 120 sites (60 CAL out-of-fold + 60 BLIND using 5-fold ensemble average for epistemic uncertainty!)
    # For CAL: use exact out-of-fold predictions to prevent optimism; for BLIND: average all 5 fold models.
    fold_preds_all = np.zeros((len(fold_models), len(ssw)), dtype=np.float64)
    fold_prior_all = np.zeros((len(fold_models), len(ssw)), dtype=np.float64)
    fold_pdet_once_all = np.zeros((len(fold_models), len(ssw)), dtype=np.float64)
    fold_mean_pdet = np.zeros((len(fold_models), len(ssw)), dtype=np.float64)

    for f_i, fm in enumerate(fold_models):
        psi0_all = fm["prior"].predict_proba(ssw[PRIOR_NUM + PRIOR_CAT])[:, 1]
        obs_c = obs.copy()
        pd_a = np.clip(fm["p_det"].predict_proba(obs_c[DET_NUM + DET_CAT])[:, 1], 0.005, 0.995)
        pf_a = np.clip(fm["p_fp"].predict_proba(obs_c[DET_NUM + DET_CAT])[:, 1], 0.005, 0.995)
        pd_a = np.maximum(pd_a, pf_a + 0.005).clip(0.01, 0.995)
        obs_c["p_det"] = pd_a
        obs_c["p_fp"] = pf_a
        vsc = obs_c["model_score"].notna()
        s_llr = np.zeros(len(obs_c), dtype=np.float64)
        if vsc.any():
            pz = np.clip(fm["score_m"].predict_proba(obs_c.loc[vsc, ["model_score"]].to_numpy())[:, 1], 1e-4, 1 - 1e-4)
            s_llr[vsc.to_numpy()] = np.clip(logit(pz) - fm["prior_logit_tr"], -4.0, 4.0)
        obs_c["score_llr"] = s_llr

        pb, agg_m = _bayesian_update(ssw, obs_c, psi0_all, use_score_llr=use_score_best, llr_weight=0.30)
        fold_preds_all[f_i] = pb
        fold_prior_all[f_i] = psi0_all
        fold_pdet_once_all[f_i] = agg_m["p_detect_at_least_once"].to_numpy()
        fold_mean_pdet[f_i] = agg_m["mean_p_det"].fillna(0.0).to_numpy()

    out_df = ssw.copy()
    out_df["psi_prior"] = fold_prior_all.mean(axis=0)
    out_df["psi_corrected"] = fold_preds_all.mean(axis=0)
    out_df["psi_epistemic_std"] = fold_preds_all.std(axis=0)
    out_df["p_detect_at_least_once"] = fold_pdet_once_all.mean(axis=0)
    out_df["mean_p_det"] = fold_mean_pdet.mean(axis=0)

    # Override CAL rows with strictly out-of-fold values for honest reporting
    cal_map = cal_ssw[["site_id", "species_id", "wave"]].copy()
    cal_map["_oof_psi"] = oof_bayes_score if use_score_best else oof_bayes_bin
    cal_map["_oof_prior"] = oof_prior
    cal_map["_oof_pdet_once"] = oof_p_det_eff
    out_df = out_df.merge(cal_map, on=["site_id", "species_id", "wave"], how="left")
    cal_mask = out_df["is_cal"]
    out_df.loc[cal_mask, "psi_corrected"] = out_df.loc[cal_mask, "_oof_psi"]
    out_df.loc[cal_mask, "psi_prior"] = out_df.loc[cal_mask, "_oof_prior"]
    out_df.loc[cal_mask, "p_detect_at_least_once"] = out_df.loc[cal_mask, "_oof_pdet_once"]
    out_df = out_df.drop(columns=["_oof_psi", "_oof_prior", "_oof_pdet_once"])

    return OccupancyResult(
        predictions_all=out_df,
        cv_comparison={"best_model": best_name, "models": cv_comp},
        fold_models=fold_models,
        best_model_name=best_name,
    )
