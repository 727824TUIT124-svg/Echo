"""
CAL-only Ghost Population ecological evidence-reasoning dataset builder for
Adaption AI (Adaptive Data + AutoScientist).

STRICT SAFEGUARDS:
- Draws ONLY from CAL sites (`is_cal == True` / present in `reference_occupancy.csv`).
- Zero BLIND rows ever enter training or validation.
- Every record preserves exact numeric evidence provenance from the offline models.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any

import pandas as pd


def _format_pair(row_id: str, scenario: str, site_id: str, evidence: dict[str, Any], interp: str, bias_note: str, unc_note: str, priority: str, action: str) -> dict[str, Any]:
    prompt = (
        "Interpret this CAL-site Ghost Population ecological monitoring record. "
        "Separate true occupancy from detection bias. Never equate zero detections with extinction.\n"
        f"Evidence JSON: {json.dumps(evidence, sort_keys=True)}"
    )
    completion = json.dumps(
        {
            "evidence_summary": f"{site_id} ({evidence.get('species_id')}, {evidence.get('wave')}) classified as {scenario}.",
            "ecological_interpretation": interp,
            "detection_bias_explanation": bias_note,
            "uncertainty_explanation": unc_note,
            "investigation_priority": priority,
            "recommended_field_verification": action,
        },
        sort_keys=True,
    )
    return {
        "id": row_id,
        "site_id": site_id,
        "split": "CAL_ONLY",
        "is_blind_record": False,
        "derived_from_real_cal_data": True,
        "scenario": scenario,
        "priority": priority,
        "prompt": prompt,
        "completion": completion,
    }


def build_cal_ghost_reasoning_dataset(
    preds_u: pd.DataFrame,
    trends: pd.DataFrame,
    obs: pd.DataFrame,
    cal_sites: set[str],
    max_per_scenario: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cal_p = preds_u[preds_u["is_cal"]].copy()
    cal_t = trends[trends["is_cal"]].copy()
    cal_o = obs[obs["is_cal"]].copy()
    assert set(cal_p["site_id"]).issubset(cal_sites), "BLIND leakage detected in CAL dataset!"

    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    idx = 0

    def add_rows(df_sub: pd.DataFrame, scenario: str, interp: str, bias: str, unc: str, prio: str, act: str):
        nonlocal idx
        added = 0
        for _, r in df_sub.iterrows():
            if added >= max_per_scenario:
                break
            key = (str(r["site_id"]), str(r["species_id"]), str(r.get("wave", "W0->W3")))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            idx += 1
            added += 1
            ev = {
                "site_id": key[0],
                "region": str(r["region"]),
                "species_id": key[1],
                "wave": key[2],
                "conservation_weight": int(r["conservation_weight"]),
                "audit_cost": int(r["audit_cost"]),
                "psi": round(float(r.get("psi_corrected", r.get("psi_w3", 0.0))), 4),
                "entropy": round(float(r.get("psi_entropy", 0.0)), 4),
                "naive_rate": round(float(r["naive_det_rate"]), 4) if pd.notna(r.get("naive_det_rate")) else None,
                "mean_p_det": round(float(r.get("mean_p_det", r.get("pdet_w3", 0.0))), 4),
            }
            rec = _format_pair(f"ghost_cal_{idx:04d}", scenario, key[0], ev, interp, bias, unc, prio, act)
            rec["label_origin"] = "heuristic_rule_priority_not_expert_verified"
            rows.append(rec)

    # 1. Present despite zero detections (real CAL occupied=1, n_det_pos=0!)
    add_rows(
        cal_p[(cal_p["occupied"] == 1) & (cal_p["n_det_pos"] == 0)],
        "present_despite_zero_det",
        "Species is confirmed present in CAL reference occupancy despite zero detector hits.",
        "False-negative sampling failure driven by low effort, noise, obstruction, or suitability mismatch.",
        "Zero detections do not establish local absence or extinction.",
        "high", "audit_sensor_and_resurvey",
    )
    # 2. Genuine occupancy decline
    add_rows(
        cal_t[cal_t["trend_class"] == "likely_genuine_local_loss"],
        "genuine_occupancy_decline",
        "Substantial posterior occupancy decline between W0 and W3 after accounting for observation effort.",
        "Detection-bias adjustment does not explain away the occupancy drop.",
        "Verify persistence with targeted field visit before declaring local extirpation.",
        "high", "prioritize_targeted_field_audit",
    )
    # 3. Low survey effort
    add_rows(
        cal_p[cal_p["mean_effort_ratio"] < 0.55],
        "low_survey_effort",
        "Effective survey coverage was severely reduced relative to scheduled duration.",
        "Short active_minutes sharply depressed detection probability P(y=1|z=1).",
        "Wide uncertainty warrants supplemental effort before trend claims.",
        "medium", "extend_active_deployment",
    )
    # 4. Noisy acoustics
    add_rows(
        cal_p[cal_p["mean_noise"] >= 0.55],
        "noisy_acoustics",
        "Elevated ambient noise may mask wildlife vocalizations.",
        "High noise_index depresses acoustic detector sensitivity.",
        "Corroborate with camera trap or calm-weather acoustic re-survey.",
        "medium", "redeploy_shielded_microphone",
    )
    # 5. Camera obstruction
    add_rows(
        cal_p[cal_p["mean_obstruction"] >= 0.45],
        "camera_obstruction",
        "Physical camera obstruction degraded visual observability.",
        "High obstruction_index reduces camera true-positive detection probability.",
        "Missed detections cannot be treated as species absence.",
        "medium", "clear_lens_and_verify_trigger",
    )
    # 6. Firmware shift (CAL surveys using F2/F3 vs F1)
    fw_sites = cal_o[cal_o["firmware"] != "F1"][["site_id", "species_id", "wave"]].drop_duplicates()
    add_rows(
        cal_p.merge(fw_sites, on=["site_id", "species_id", "wave"], how="inner"),
        "firmware_shift",
        "Survey wave incorporated updated detector firmware relative to baseline.",
        "Firmware changes can shift both recall and false-positive rate across waves.",
        "Use firmware-adjusted p_det and p_fp rather than raw detection counts.",
        "medium", "cross_calibrate_firmware_outputs",
    )
    # 7. Conflicting detector outputs (some positive, some negative within same site/species/wave)
    add_rows(
        cal_p[(cal_p["n_det_pos"] > 0) & (cal_p["n_det_pos"] < cal_p["n_informative"])],
        "conflicting_detectors",
        "Replicate surveys disagree (mixed detections and non-detections).",
        "Imperfect detection and occasional false positives cause replicate inconsistency.",
        "Bayesian logit aggregation weighs each replicate by its specific p_det and p_fp.",
        "medium", "review_high_score_replicate_clips",
    )
    # 8. Missing observations
    add_rows(
        cal_p[cal_p["n_missing_det"] >= 2],
        "missing_observations",
        "Multiple detector outputs are missing for this site-species-wave.",
        "Missing outputs are treated as uninformative (likelihood ratio 1.0), never zero.",
        "Reduced informative sample count inflates occupancy posterior uncertainty.",
        "medium", "recover_raw_logs_or_resurvey",
    )
    # 9. Habitat changes
    add_rows(
        cal_t[cal_t["trend_class"] == "habitat_associated_decline"],
        "habitat_change",
        "Occupancy decline co-occurs with canopy loss, fragmentation, or disturbance rise.",
        "Ecological pressure compounds any changes in survey reliability.",
        "Separate habitat-driven decline from sensor degradation during site audit.",
        "high", "conduct_habitat_and_species_audit",
    )
    # 10. High-uncertainty sites
    add_rows(
        cal_p[cal_p["high_uncertainty"] == 1].sort_values("psi_entropy", ascending=False),
        "high_uncertainty_site",
        "Posterior occupancy probability lies near maximum entropy or relies on few informative replicates.",
        "Residual ambiguity persists even after detection-bias modeling.",
        "High expected information gain makes this observation a strong audit candidate.",
        "high", "include_in_field_verification_pool",
    )
    # 11. Field verification prioritization
    add_rows(
        cal_t.sort_values("loss_risk_score", ascending=False),
        "field_verification_priority",
        "Elevated weighted heuristic risk score for undetected local species decline.",
        "Prioritized jointly on expected information gain, heuristic loss risk score, and audit cost.",
        "Verify within the 30-unit regional budget constraint (>=2 sites/region).",
        "high", "allocate_field_verification_unit",
    )

    blind_hits = sum(1 for r in rows if r["site_id"] not in cal_sites)
    assert blind_hits == 0, f"BLIND leakage detected: {blind_hits} rows!"

    unique_prompts = len({r["prompt"] for r in rows})
    validation = {
        "total_rows": len(rows),
        "unique_prompts": unique_prompts,
        "duplicate_prompts": len(rows) - unique_prompts,
        "blind_site_leakage_count": blind_hits,
        "all_cal_only": blind_hits == 0,
        "label_origin": "heuristic_rule_priority_not_expert_verified",
        "by_scenario": dict(Counter(r["scenario"] for r in rows)),
        "by_priority": dict(Counter(r["priority"] for r in rows)),
    }
    return rows, validation
