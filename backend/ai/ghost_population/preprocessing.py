"""
Deterministic cleaning, deduplication, duration repair, missingness flagging,
and provenance-preserving joins for all 6 Ghost Population datasets.

Key scientific safeguards:
- Missing detector outputs are flagged `detector_missing=1` (NOT set to 0 absence!).
- Zero/negative active minutes are flagged `zero_effort=1` (uninformative replicate).
- Original raw CSVs are never modified.
- BLIND sites are strictly separated from CAL labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from backend.ai.ghost_population.ingestion import RawGhostBundle

WAVE_ORDER = {"W0": 0, "W1": 1, "W2": 2, "W3": 3}


@dataclass
class CleanGhostBundle:
    sites: pd.DataFrame
    species: pd.DataFrame
    habitat: pd.DataFrame
    reference_occupancy: pd.DataFrame
    surveys: pd.DataFrame
    detector_outputs: pd.DataFrame
    observations: pd.DataFrame  # Joined survey × species × site × habitat × species metadata
    cal_sites: set[str]
    blind_sites: set[str]
    quality_report: dict[str, Any]


def _up(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper()


def _lo(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def clean_ghost_bundle(raw: RawGhostBundle) -> CleanGhostBundle:
    # 1. Sites & Species normalization
    sites = raw.sites.copy()
    sites["site_id"] = _up(sites["site_id"])
    sites["region"] = _up(sites["region"])
    sites["audit_cost"] = pd.to_numeric(sites["audit_cost"], errors="raise").astype(int)
    sites = sites.drop_duplicates("site_id", keep="first").sort_values("site_id").reset_index(drop=True)

    species = raw.species.copy()
    species["species_id"] = _up(species["species_id"])
    species["guild"] = _lo(species["guild"])
    species = species.drop_duplicates("species_id", keep="first").sort_values("species_id").reset_index(drop=True)

    # 2. Reference occupancy (CAL ONLY)
    ref = raw.reference_occupancy.copy()
    ref["site_id"] = _up(ref["site_id"])
    ref["species_id"] = _up(ref["species_id"])
    ref["wave"] = _up(ref["wave"])
    ref["occupied"] = pd.to_numeric(ref["occupied"], errors="raise").astype(int)
    ref = ref.drop_duplicates(["site_id", "species_id", "wave"], keep="first").reset_index(drop=True)

    cal_sites = set(ref["site_id"].unique())
    all_sites = set(sites["site_id"].unique())
    blind_sites = all_sites - cal_sites
    sites["split"] = sites["site_id"].apply(lambda x: "CAL" if x in cal_sites else "BLIND")

    # 3. Habitat deduplication (keep record with fewest nulls; deterministic tiebreak) + imputation
    hab = raw.habitat.copy()
    hab["site_id"] = _up(hab["site_id"])
    hab["wave"] = _up(hab["wave"])
    hab_cols = ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]
    hab["_nonnull"] = hab[hab_cols].notna().sum(axis=1)
    hab = (
        hab.sort_values(["site_id", "wave", "_nonnull"], ascending=[True, True, False])
        .drop_duplicates(["site_id", "wave"], keep="first")
        .drop(columns=["_nonnull"])
        .reset_index(drop=True)
    )
    hab_dups_resolved = int(len(raw.habitat) - len(hab))

    # Flag missing habitat covariates BEFORE imputing using region+wave medians (unsupervised!)
    hab = hab.merge(sites[["site_id", "region", "initial_canopy"]], on="site_id", how="left")
    hab["habitat_any_missing"] = hab[hab_cols].isna().any(axis=1).astype(int)
    for col in hab_cols:
        hab[col] = pd.to_numeric(hab[col], errors="coerce")
        med_rw = hab.groupby(["region", "wave"])[col].transform("median")
        med_w = hab.groupby("wave")[col].transform("median")
        hab[col] = hab[col].fillna(med_rw).fillna(med_w).fillna(hab[col].median())
    # Wave-0 deltas relative to baseline site habitat
    w0_hab = hab[hab["wave"] == "W0"][["site_id", *hab_cols]].rename(
        columns={c: f"{c}_w0" for c in hab_cols}
    )
    hab = hab.merge(w0_hab, on="site_id", how="left")
    for col in hab_cols:
        hab[f"delta_{col}"] = hab[col] - hab[f"{col}_w0"]
    hab = hab.drop(columns=["region", "initial_canopy", *[f"{c}_w0" for c in hab_cols]])

    # 4. Surveys deduplication & duration/quality cleaning
    surv = raw.surveys.copy()
    surv["survey_id"] = _up(surv["survey_id"])
    surv["site_id"] = _up(surv["site_id"])
    surv["wave"] = _up(surv["wave"])
    surv["modality"] = _lo(surv["modality"])
    surv["firmware"] = _up(surv["firmware"])
    surv["time_of_day"] = _lo(surv["time_of_day"])
    surv["scheduled_minutes"] = pd.to_numeric(surv["scheduled_minutes"], errors="coerce").fillna(60.0)
    am_raw = pd.to_numeric(surv["active_minutes"], errors="coerce")
    surv["active_minutes_missing"] = am_raw.isna().astype(int)
    surv["active_minutes_negative"] = (am_raw < 0).astype(int)
    surv["active_minutes_overscheduled"] = (am_raw > surv["scheduled_minutes"]).astype(int)
    surv["active_minutes_invalid"] = (
        (surv["active_minutes_missing"] == 1)
        | (surv["active_minutes_negative"] == 1)
        | (surv["active_minutes_overscheduled"] == 1)
    ).astype(int)

    cov_cols = ["active_minutes", "noise_index", "obstruction_index", "rain_index"]
    surv["_nonnull"] = surv[cov_cols].notna().sum(axis=1)
    surv = (
        surv.sort_values(["survey_id", "_nonnull"], ascending=[True, False])
        .drop_duplicates("survey_id", keep="first")
        .drop(columns=["_nonnull"])
        .reset_index(drop=True)
    )
    surv_dups_resolved = int(len(raw.surveys) - len(surv))

    # Re-parse active_minutes after dedup & clip to [0, scheduled_minutes]
    am = pd.to_numeric(surv["active_minutes"], errors="coerce")
    surv["active_minutes_raw"] = am
    surv["active_minutes"] = am.clip(lower=0.0, upper=surv["scheduled_minutes"])
    surv["zero_effort"] = ((surv["active_minutes"] == 0.0) | (surv["active_minutes"].isna())).astype(int)
    # Impute missing covariate indices with modality+wave medians (unsupervised) and flag missingness
    for col in ("noise_index", "obstruction_index", "rain_index"):
        surv[f"{col}_missing"] = surv[col].isna().astype(int)
        surv[col] = pd.to_numeric(surv[col], errors="coerce")
        med_mw = surv.groupby(["modality", "wave"])[col].transform("median")
        surv[col] = surv[col].fillna(med_mw).fillna(surv[col].median())
    surv["active_minutes_imputed"] = surv["active_minutes"].fillna(
        surv.groupby("modality")["active_minutes"].transform("median")
    )
    surv["effort_ratio"] = (surv["active_minutes_imputed"] / surv["scheduled_minutes"]).clip(0.0, 1.0)
    surv["log_active_min"] = np.log1p(surv["active_minutes_imputed"].clip(lower=0.0))

    # 5. Detector outputs: parse string booleans & percentages BEFORE numeric coercion!
    det = raw.detector_outputs.copy()
    det["survey_id"] = _up(det["survey_id"])
    det["species_id"] = _up(det["species_id"])

    # reported_detection: handle 'true'/'false' strings explicitly instead of coercing to NaN
    rd_raw = det["reported_detection"]
    rd_orig_na = int(rd_raw.isna().sum())
    rd_str = rd_raw.astype(str).str.strip().str.lower()
    rd_bool_map = {"true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0}
    rd_bool_mask = rd_raw.notna() & rd_str.isin(rd_bool_map)
    rd_bool_parsed = int(rd_bool_mask.sum())
    rd_num = pd.to_numeric(rd_raw, errors="coerce")
    rd_num = rd_num.where(~rd_bool_mask, rd_str.map(rd_bool_map))
    rd_invalid_coerced = int((rd_raw.notna() & rd_num.isna()).sum())
    det["reported_detection"] = rd_num

    # model_score: handle percentage strings ('19.93%' -> 0.1993) and flag out-of-range [<0, >1]
    ms_raw = det["model_score"]
    ms_orig_na = int(ms_raw.isna().sum())
    ms_str = ms_raw.astype(str).str.strip()
    ms_pct_mask = ms_raw.notna() & ms_str.str.endswith("%")
    ms_pct_parsed = int(ms_pct_mask.sum())
    ms_num = pd.to_numeric(ms_raw, errors="coerce")
    if ms_pct_mask.any():
        pct_vals = pd.to_numeric(ms_str[ms_pct_mask].str.rstrip("%").str.strip(), errors="coerce") / 100.0
        ms_num.loc[ms_pct_mask] = pct_vals
    ms_invalid_coerced = int((ms_raw.notna() & ms_num.isna()).sum())
    det["model_score_out_of_range"] = ((ms_num < 0.0) | (ms_num > 1.0)).astype(int)
    ms_out_of_range_raw = int(det["model_score_out_of_range"].sum())
    det["model_score"] = ms_num.clip(lower=0.0, upper=1.0)

    # event_count: flag negative values and clip >= 0 (preserve NaN separately)
    ec_raw = det["event_count"]
    ec_orig_na = int(ec_raw.isna().sum())
    ec_num = pd.to_numeric(ec_raw, errors="coerce")
    det["event_count_negative"] = (ec_num < 0.0).astype(int)
    ec_neg_raw = int(det["event_count_negative"].sum())
    det["event_count"] = ec_num.clip(lower=0.0)

    det["_nonnull"] = det[["reported_detection", "model_score", "event_count"]].notna().sum(axis=1)
    det = (
        det.sort_values(["survey_id", "species_id", "_nonnull", "model_score"], ascending=[True, True, False, False])
        .drop_duplicates(["survey_id", "species_id"], keep="first")
        .drop(columns=["_nonnull"])
        .reset_index(drop=True)
    )
    det_dups_resolved = int(len(raw.detector_outputs) - len(det))
    # Never turn missing detection into 0! Keep explicit flag
    det["detector_missing"] = det["reported_detection"].isna().astype(int)
    det["score_missing"] = det["model_score"].isna().astype(int)
    det["event_missing"] = det["event_count"].isna().astype(int)

    # 6. Join into full observation matrix (preserves every valid survey × species row)
    obs = (
        det.merge(surv, on="survey_id", how="inner")
        .merge(sites, on="site_id", how="left")
        .merge(hab, on=["site_id", "wave"], how="left")
        .merge(species, on="species_id", how="left")
    )
    obs["wave_num"] = obs["wave"].map(WAVE_ORDER).astype(int)
    # Effective suitability for the actual survey modality
    obs["modality_suitability"] = np.where(
        obs["modality"] == "audio",
        obs["audio_suitability"],
        obs["camera_suitability"],
    )
    # Informative replicate: detector not missing AND not confirmed zero/negative active minutes
    obs["is_informative"] = (
        (obs["detector_missing"] == 0)
        & (obs["zero_effort"] == 0)
        & (obs["active_minutes_negative"] == 0)
    ).astype(int)

    # Attach CAL labels ONLY (BLIND sites stay strictly NaN!)
    obs = obs.merge(ref, on=["site_id", "species_id", "wave"], how="left")
    obs["is_cal"] = obs["split"] == "CAL"

    report = {
        "raw_counts": {
            "habitat": int(len(raw.habitat)),
            "surveys": int(len(raw.surveys)),
            "detector_outputs": int(len(raw.detector_outputs)),
        },
        "clean_counts": {
            "sites": int(len(sites)),
            "species": int(len(species)),
            "habitat": int(len(hab)),
            "surveys": int(len(surv)),
            "detector_outputs": int(len(det)),
            "observations_joined": int(len(obs)),
            "cal_sites": len(cal_sites),
            "blind_sites": len(blind_sites),
        },
        "deduplication": {
            "habitat_duplicates_resolved": hab_dups_resolved,
            "surveys_duplicates_resolved": surv_dups_resolved,
            "detector_duplicates_resolved": det_dups_resolved,
        },
        "flags_after_clean": {
            "surveys_zero_effort": int(surv["zero_effort"].sum()),
            "surveys_invalid_duration": int(surv["active_minutes_invalid"].sum()),
            "surveys_invalid_and_zero_overlap": int(((surv["active_minutes_invalid"] == 1) & (surv["zero_effort"] == 1)).sum()),
            "surveys_unique_affected_any": int(((surv["active_minutes_invalid"] == 1) | (surv["zero_effort"] == 1)).sum()),
            "detector_missing_rows": int(det["detector_missing"].sum()),
            "score_missing_rows": int(det["score_missing"].sum()),
            "event_missing_rows": int(det["event_missing"].sum()),
            "informative_observations": int(obs["is_informative"].sum()),
            "uninformative_observations": int((obs["is_informative"] == 0).sum()),
            "blind_rows_with_ref_label": int(obs.loc[~obs["is_cal"], "occupied"].notna().sum()),
        },
        "parsing_reconciliation": {
            "reported_detection": {
                "raw_missing": rd_orig_na,
                "bool_strings_parsed": rd_bool_parsed,
                "invalid_coerced_to_na": rd_invalid_coerced,
                "final_missing_after_dedup": int(det["detector_missing"].sum()),
            },
            "model_score": {
                "raw_missing": ms_orig_na,
                "percent_strings_parsed": ms_pct_parsed,
                "invalid_coerced_to_na": ms_invalid_coerced,
                "out_of_range_clipped_raw": ms_out_of_range_raw,
                "final_missing_after_dedup": int(det["score_missing"].sum()),
            },
            "event_count": {
                "raw_missing": ec_orig_na,
                "negative_clipped_raw": ec_neg_raw,
                "final_missing_after_dedup": int(det["event_missing"].sum()),
            },
        },
        "rules": {
            "identifiers": "Trimmed whitespace and uppercased IDs/wave/firmware; lowercased modality/time_of_day/guild.",
            "duplicates": "Retained most-complete row (fewest nulls) with deterministic key sort tie-break.",
            "durations": "Clipped active_minutes to [0, scheduled_minutes]; zero/negative flagged as zero_effort (uninformative).",
            "missing_detections": "Explicitly retained as NaN with detector_missing=1; NEVER imputed as absence.",
            "blind_isolation": "Verified 0 BLIND rows carry reference_occupancy labels.",
        },
    }
    return CleanGhostBundle(
        sites=sites,
        species=species,
        habitat=hab,
        reference_occupancy=ref,
        surveys=surv,
        detector_outputs=det,
        observations=obs,
        cal_sites=cal_sites,
        blind_sites=blind_sites,
        quality_report=report,
    )
