"""Comprehensive raw data-quality audit & CAL/BLIND split verification."""
from __future__ import annotations

from typing import Any

import pandas as pd

from backend.ai.ghost_population.ingestion import RawGhostBundle


def _norm_upper(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def audit_raw_bundle(raw: RawGhostBundle) -> dict[str, Any]:
    s_id = _norm_upper(raw.surveys["survey_id"])
    det_s_id = _norm_upper(raw.detector_outputs["survey_id"])
    det_sp_id = _norm_upper(raw.detector_outputs["species_id"])
    hab_si = _norm_upper(raw.habitat["site_id"])
    hab_w = _norm_upper(raw.habitat["wave"])

    ref_sites = set(_norm_upper(raw.reference_occupancy["site_id"]))
    all_sites = set(_norm_upper(raw.sites["site_id"]))
    blind_sites = all_sites - ref_sites

    sites_norm = raw.sites.copy()
    sites_norm["_site_norm"] = _norm_upper(sites_norm["site_id"])
    sites_norm["_reg_norm"] = _norm_upper(sites_norm["region"])
    sites_norm["split"] = sites_norm["_site_norm"].apply(lambda x: "CAL" if x in ref_sites else "BLIND")
    region_split = (
        sites_norm.groupby(["_reg_norm", "split"]).size().unstack(fill_value=0).to_dict(orient="index")
    )

    am = pd.to_numeric(raw.surveys["active_minutes"], errors="coerce")
    sm = pd.to_numeric(raw.surveys["scheduled_minutes"], errors="coerce")

    det_ws = int((raw.detector_outputs["species_id"].astype(str) != raw.detector_outputs["species_id"].astype(str).str.strip()).sum())
    surv_mod_raw = sorted(raw.surveys["modality"].dropna().astype(str).unique().tolist())
    surv_fw_raw = sorted(raw.surveys["firmware"].dropna().astype(str).unique().tolist())
    surv_tod_raw = sorted(raw.surveys["time_of_day"].dropna().astype(str).unique().tolist())
    surv_wave_raw = sorted(raw.surveys["wave"].dropna().astype(str).unique().tolist())

    return {
        "row_counts_raw": {
            "sites": int(len(raw.sites)),
            "species": int(len(raw.species)),
            "habitat_by_wave": int(len(raw.habitat)),
            "reference_occupancy": int(len(raw.reference_occupancy)),
            "surveys": int(len(raw.surveys)),
            "detector_outputs": int(len(raw.detector_outputs)),
        },
        "cal_blind_verification": {
            "total_sites": len(all_sites),
            "cal_sites": len(ref_sites),
            "blind_sites": len(blind_sites),
            "overlap_cal_blind": len(ref_sites & blind_sites),
            "by_region": region_split,
            "derivation": "CAL = sites present in reference_occupancy.csv; BLIND = remaining sites (never site-number order).",
        },
        "duplicates": {
            "sites_site_id": int(_norm_upper(raw.sites["site_id"]).duplicated().sum()),
            "species_species_id": int(_norm_upper(raw.species["species_id"]).duplicated().sum()),
            "habitat_site_wave": int(pd.DataFrame({"s": hab_si, "w": hab_w}).duplicated().sum()),
            "surveys_survey_id": int(s_id.duplicated().sum()),
            "detector_survey_species": int(pd.DataFrame({"s": det_s_id, "sp": det_sp_id}).duplicated().sum()),
            "reference_site_species_wave": int(
                raw.reference_occupancy.assign(
                    _s=_norm_upper(raw.reference_occupancy["site_id"]),
                    _sp=_norm_upper(raw.reference_occupancy["species_id"]),
                    _w=_norm_upper(raw.reference_occupancy["wave"]),
                ).duplicated(["_s", "_sp", "_w"]).sum()
            ),
        },
        "missing_values": {
            "habitat": {k: int(v) for k, v in raw.habitat.isna().sum().items() if v > 0},
            "surveys": {k: int(v) for k, v in raw.surveys.isna().sum().items() if v > 0},
            "detector_outputs": {k: int(v) for k, v in raw.detector_outputs.isna().sum().items() if v > 0},
        },
        "duration_anomalies": {
            "active_minutes_null": int(am.isna().sum()),
            "active_minutes_negative": int((am < 0).sum()),
            "active_minutes_zero": int((am == 0).sum()),
            "active_exceeds_scheduled": int((am > sm).sum()),
            "active_min": float(am.min()) if am.notna().any() else None,
            "active_max": float(am.max()) if am.notna().any() else None,
        },
        "join_integrity": {
            "detector_unmatched_survey_ids": int((~det_s_id.isin(set(s_id))).sum()),
            "detector_unmatched_species_ids": int((~det_sp_id.isin(set(_norm_upper(raw.species["species_id"])))).sum()),
            "surveys_unmatched_site_ids": int((~_norm_upper(raw.surveys["site_id"]).isin(all_sites)).sum()),
            "habitat_unmatched_site_ids": int((~hab_si.isin(all_sites)).sum()),
        },
        "formatting_inconsistencies": {
            "detector_species_whitespace_rows": det_ws,
            "survey_wave_raw_values": surv_wave_raw,
            "survey_modality_raw_values": surv_mod_raw,
            "survey_firmware_raw_values": surv_fw_raw,
            "survey_time_of_day_raw_values": surv_tod_raw,
        },
        "raw_sha256": raw.sha256,
    }
