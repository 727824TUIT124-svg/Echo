"""
Reproducible EchoTrace × Adaption AI pipeline runner.

Usage:
  python scripts/validation/run_phase4_adaption.py
  $env:ADAPTION_API_KEY="pt_live_..."; python scripts/validation/run_phase4_adaption.py --execute-cloud --estimate-only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.integrations.adaption.config import (
    ADAPTION_CLEAN_EXPORT,
    ADAPTION_COMBINED_TRAIN,
    ADAPTION_EXP_DIR,
    ADAPTION_RAW_EXPORT,
    ADAPTION_REPORT_JSON,
    ADAPTION_SYNTH_EXPORT,
)
from backend.integrations.adaption.dataset_optimizer import (
    build_raw_observation_records,
    export_jsonl,
    optimize_dataset_local,
)
from backend.integrations.adaption.evaluation import summarize_adaption_pipeline
from backend.integrations.adaption.synthetic_generator import (
    generate_synthetic_reasoning_dataset,
    validate_synthetic_dataset,
)
from backend.integrations.adaption.training import (
    run_cloud_adaption_pipeline,
    train_local_reasoning_priority_baseline,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute-cloud", action="store_true", help="Call live Adaption cloud API (requires ADAPTION_API_KEY).")
    parser.add_argument("--estimate-only", action="store_true", default=True, help="Default to estimate=True to protect credits.")
    parser.add_argument("--launch-training", action="store_true", help="Launch AutoScientist training when --no-estimate is set.")
    parser.add_argument("--no-estimate", action="store_true", help="Disable estimate-only mode and execute credit-bearing Adaption jobs.")
    args = parser.parse_args()

    ADAPTION_EXP_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Real dataset audit & cleaning
    raw = build_raw_observation_records(ROOT)
    export_jsonl(raw, ADAPTION_RAW_EXPORT)
    cleaned, ds_report = optimize_dataset_local(raw)
    export_jsonl(cleaned, ADAPTION_CLEAN_EXPORT)

    # 2. Controlled, validated synthetic biodiversity reasoning dataset
    synth = generate_synthetic_reasoning_dataset(seed=42, per_scenario=12)
    synth_val = validate_synthetic_dataset(synth)
    export_jsonl(synth, ADAPTION_SYNTH_EXPORT)
    export_jsonl(
        [{"prompt": r["prompt"], "completion": r["completion"], "is_synthetic": True, "scenario": r["scenario"]} for r in synth],
        ADAPTION_COMBINED_TRAIN,
    )

    # 3. Local baseline reasoning priority model (explicitly NOT claimed as Adaption-trained)
    local_eval = train_local_reasoning_priority_baseline(synth, seed=42)

    # 4. Optional live Adaption cloud workflow
    if args.execute_cloud:
        cloud_res = run_cloud_adaption_pipeline(
            ADAPTION_COMBINED_TRAIN,
            launch_training=args.launch_training,
            estimate_only=not args.no_estimate,
        )
    else:
        cloud_res = run_cloud_adaption_pipeline(ADAPTION_COMBINED_TRAIN, launch_training=False, estimate_only=True)

    summary = summarize_adaption_pipeline(ds_report, synth_val, local_eval, cloud_res)
    ADAPTION_REPORT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
