"""
End-to-end Phase 5 runner: Ghost Population + CAL-only Adaption AI dataset & pipeline.
100% functional offline; Adaption cloud execution runs only when ADAPTION_API_KEY
is configured and --execute-cloud is passed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.ai.ghost_population.detection_model import fit_detection_bias_model
from backend.ai.ghost_population.ingestion import load_raw_ghost_data
from backend.ai.ghost_population.occupancy_model import fit_and_predict_occupancy
from backend.ai.ghost_population.preprocessing import clean_ghost_bundle
from backend.ai.ghost_population.reporting import EXP_GHOST_DIR, export_ghost_outputs
from backend.ai.ghost_population.site_optimizer import optimize_verification_sites
from backend.ai.ghost_population.trend_analysis import analyze_temporal_trends
from backend.ai.ghost_population.uncertainty import quantify_uncertainty
from backend.ai.ghost_population.validation import audit_raw_bundle
from backend.integrations.adaption.client import EchoTraceAdaptionClient
from backend.integrations.adaption.dataset_optimizer import export_jsonl
from backend.integrations.adaption.ghost_dataset import build_cal_ghost_reasoning_dataset
from backend.integrations.adaption.training import run_cloud_adaption_pipeline, train_local_reasoning_priority_baseline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute-cloud", action="store_true")
    parser.add_argument("--no-estimate", action="store_true")
    parser.add_argument("--launch-training", action="store_true")
    args = parser.parse_args()

    # 1. Load & audit raw datasets (untouched originals)
    raw = load_raw_ghost_data()
    raw_audit = audit_raw_bundle(raw)

    # 2. Deterministic cleaning & CAL/BLIND separation
    clean = clean_ghost_bundle(raw)

    # 3. Detection-bias model (CAL only, 5-fold site-grouped CV)
    det_model = fit_detection_bias_model(clean.observations)

    # 4. Hierarchical Bayesian occupancy model (CAL only, 5-fold site-grouped CV -> ALL 120 sites)
    occ_res = fit_and_predict_occupancy(clean.observations)

    # 5. Uncertainty quantification
    preds_u = quantify_uncertainty(occ_res.predictions_all)

    # 6. Temporal trends (W0 -> W3)
    trends_df, trend_summary = analyze_temporal_trends(preds_u)

    # 7. Exact MILP field verification optimization (budget <= 30, >= 2/region)
    selected_all, opt_report_all = optimize_verification_sites(trends_df, budget=30, min_per_region=2, candidates_only_blind=False)
    selected_blind, opt_report_blind = optimize_verification_sites(trends_df, budget=30, min_per_region=2, candidates_only_blind=True)

    # 8. Adaption CAL-only ecological reasoning dataset
    ghost_rows, ghost_val = build_cal_ghost_reasoning_dataset(preds_u, trends_df, clean.observations, clean.cal_sites, max_per_scenario=10)
    ghost_jsonl = EXP_GHOST_DIR / "ghost_cal_adaption_dataset.jsonl"
    export_jsonl(ghost_rows, ghost_jsonl)

    local_ghost_baseline = train_local_reasoning_priority_baseline(
        [
            {
                "prompt": r["prompt"],
                "label_priority": r["priority"],
                "site_id": r["site_id"],
                "scenario": r["scenario"],
            }
            for r in ghost_rows
        ],
        seed=42,
    )
    adaption_client = EchoTraceAdaptionClient()
    cloud_res = run_cloud_adaption_pipeline(
        ghost_jsonl,
        client=adaption_client,
        launch_training=args.launch_training,
        estimate_only=not args.no_estimate,
    )

    # 9. Export all artifacts (primary FIELD_VERIFICATION_PLAN.csv uses full 120-site pool + BLIND plan saved separately)
    summary = {
        "raw_audit": raw_audit,
        "cleaning_report": clean.quality_report,
        "detection_bias_cv": det_model.cv_metrics,
        "occupancy_cv_comparison": occ_res.cv_comparison,
        "temporal_trends": trend_summary,
        "optimization_all_120_sites": opt_report_all,
        "optimization_blind_60_only": opt_report_blind,
        "adaption_ghost": {
            "dataset_validation": ghost_val,
            "local_baseline_not_adaption_trained": local_ghost_baseline,
            "cloud_status": cloud_res,
        },
    }
    paths = export_ghost_outputs(preds_u, selected_all, summary)
    selected_blind.to_csv(EXP_GHOST_DIR / "FIELD_VERIFICATION_PLAN_BLIND_ONLY.csv", index=False)
    trends_df.to_csv(EXP_GHOST_DIR / "site_species_trends.csv", index=False)

    print("=== PHASE 5 GHOST POPULATION COMPLETE ===")
    print("Paths:", paths)
    print("Detection CV (p_y1|z1):", det_model.cv_metrics["true_detection_p_y1_given_z1"])
    print("Detection CV (p_y1|z0):", det_model.cv_metrics["false_positive_p_y1_given_z0"])
    print("Occupancy CV models:", json.dumps(occ_res.cv_comparison, indent=2))
    print("Trends:", json.dumps(trend_summary["overall_trend_counts"], indent=2))
    print("MILP ALL-120:", json.dumps(opt_report_all, indent=2))
    print("MILP BLIND-60:", json.dumps(opt_report_blind, indent=2))
    print("Adaption Ghost:", json.dumps(ghost_val, indent=2))
    print("Adaption Cloud Executed:", cloud_res["cloud_executed"])


if __name__ == "__main__":
    main()
