"""Evaluation helpers comparing raw vs adapted datasets and local vs cloud reasoning models."""
from __future__ import annotations

from typing import Any


def summarize_adaption_pipeline(
    dataset_report: dict[str, Any],
    synthetic_validation: dict[str, Any],
    local_reasoning_eval: dict[str, Any],
    cloud_result: dict[str, Any],
) -> dict[str, Any]:
    return {
        "dataset_optimization": dataset_report,
        "synthetic_validation": synthetic_validation,
        "local_reasoning_baseline": local_reasoning_eval,
        "adaption_cloud_status": cloud_result,
        "scientific_honesty_note": (
            "Adaption SDK (adaption 0.21.0) is installed and integrated in "
            "backend/integrations/adaption/. Live AutoScientist cloud fine-tuning "
            "requires ADAPTION_API_KEY and is NOT claimed unless cloud_executed=True "
            "with a verified autoscientist_run_id."
        ),
    }
