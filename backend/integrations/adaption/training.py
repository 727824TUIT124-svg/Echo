"""
Adaption AutoScientist training workflow + honest local reasoning baseline.

- Cloud AutoScientist training uses the official `adaption` SDK when
  ADAPTION_API_KEY is present (`estimate=True` default for Adaptive Data).
- When ADAPTION_API_KEY is not configured, NO cloud run is faked or claimed;
  only a clearly labeled local baseline (`local_baseline_not_adaption_trained`)
  is trained and evaluated for reproducible comparison.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from backend.integrations.adaption.client import EchoTraceAdaptionClient
from backend.utils.sklearn_compat import make_logistic_regression


def run_cloud_adaption_pipeline(
    dataset_path: Path,
    client: EchoTraceAdaptionClient | None = None,
    *,
    launch_training: bool = False,
    estimate_only: bool = True,
) -> dict[str, Any]:
    """
    Reproducible Adaption cloud workflow:
    1. Upload JSONL (`datasets.upload_file`)
    2. Call Adaptive Data (`datasets.adapt(..., estimate=True)` by default!)
    3. Optionally launch AutoScientist (`autoscientist.create(training_method='instruction')`)
    """
    c = client or EchoTraceAdaptionClient()
    status = c.status_summary()
    if not c.is_configured():
        return {
            "cloud_executed": False,
            "reason": "ADAPTION_API_KEY is not configured in environment.",
            "client_status": status,
            "next_command": (
                "$env:ADAPTION_API_KEY='pt_live_...'; "
                "python scripts/validation/run_phase4_adaption.py --execute-cloud --estimate-only"
            ),
        }

    upload = c.upload_dataset(dataset_path)
    dataset_id = getattr(upload, "dataset_id", None) or getattr(upload, "id", None)
    adapt_resp = c.adapt_dataset(
        dataset_id,
        column_mapping={"prompt": "prompt", "completion": "completion"},
        estimate=estimate_only,
    )
    out: dict[str, Any] = {
        "cloud_executed": True,
        "dataset_id": dataset_id,
        "estimate_only": estimate_only,
        "adapt_response": str(adapt_resp),
        "autoscientist_run_id": None,
    }
    if launch_training and not estimate_only and dataset_id:
        run = c.start_autoscientist_run(dataset_id, training_method="instruction")
        out["autoscientist_run_id"] = getattr(run, "run_id", None) or getattr(run, "id", None)
    return out


def train_local_reasoning_priority_baseline(rows: list[dict[str, Any]], seed: int = 42) -> dict[str, Any]:
    """
    Train & evaluate a local TF-IDF + LogisticRegression baseline predicting
    investigation priority (`low` / `medium` / `high`) from grounded evidence prompts.

    Explicitly tagged `local_baseline_not_adaption_trained`.
    """
    prompts = [r["prompt"] for r in rows]
    labels = [r["label_priority"] for r in rows]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    preds, trues = [], []
    for tr_i, te_i in skf.split(prompts, labels):
        pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), max_features=1200),
            make_logistic_regression(c_val=2.0, class_weight="balanced", max_iter=1000),
        )
        pipe.fit([prompts[i] for i in tr_i], [labels[i] for i in tr_i])
        preds.extend(pipe.predict([prompts[i] for i in te_i]))
        trues.extend([labels[i] for i in te_i])

    return {
        "model_origin": "local_baseline_not_adaption_trained",
        "adaption_autoscientist_trained": False,
        "cv_scheme": "StratifiedKFold(n_splits=5, seed=42)",
        "sample_count": len(rows),
        "accuracy": round(float(accuracy_score(trues, preds)), 4),
        "macro_f1": round(float(f1_score(trues, preds, average="macro")), 4),
        "classes": sorted(set(labels)),
    }
