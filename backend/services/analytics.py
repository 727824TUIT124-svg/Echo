import csv
import functools
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from backend.models.registry import registry
from backend.services.inference import decide_batch, score_features
from backend.utils.config import CLUSTER_TASKS, DATASET_PROVENANCE, ROOT_DIR, TASKS


def _read_csv_cached(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@functools.lru_cache(maxsize=16)
def load_predictions_csv(task: str) -> tuple[dict[str, str], ...]:
    return tuple(_read_csv_cached(ROOT_DIR / f"{task}_predictions.csv"))


@functools.lru_cache(maxsize=8)
def load_clusters_csv(task: str) -> tuple[dict[str, str], ...]:
    return tuple(_read_csv_cached(ROOT_DIR / f"{task}_clusters.csv"))


@functools.lru_cache(maxsize=8)
def compute_task_metrics(task: str) -> dict[str, Any]:
    """
    Compute full, reproducible evaluation metrics directly from the original
    cached feature archive and trained model file (strictly read-only).
    """
    feat_path = ROOT_DIR / f"{task}_features.npz"
    saved_metrics_path = ROOT_DIR / f"{task}_metrics.json"
    saved_metrics = json.loads(saved_metrics_path.read_text(encoding="utf-8")) if saved_metrics_path.exists() else {}

    model = registry.get_classifier(task)
    with np.load(feat_path, allow_pickle=False) as q:
        X = q["X"].astype(np.float64)
        meta = q["meta"]

    y, s, group = meta[:, 1:4].T
    tr = s == "train"
    val = s == "val"
    proxy = s == "proxy"
    test = s == "test"
    u = s == "unknown"
    ev = test | u

    pred, p, _gap, dist, _pm = score_features(model, X[ev])
    decisions = decide_batch(model, X[ev])
    unknown = u[ev]
    known_mask = ~unknown
    statuses = np.array([d["status"] for d in decisions])

    labels = model["classes"].tolist()
    y_test = y[test]
    p_test = pred[known_mask]

    acc = float(accuracy_score(y_test, p_test))
    macro_p = float(precision_score(y_test, p_test, average="macro", zero_division=0))
    macro_r = float(recall_score(y_test, p_test, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_test, p_test, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, p_test, labels=labels).tolist()

    conf_auroc = float(roc_auc_score(unknown, 1.0 - p))
    conf_pr_auc = float(average_precision_score(unknown, 1.0 - p))
    dist_auroc = float(roc_auc_score(unknown, dist))
    dist_pr_auc = float(average_precision_score(unknown, dist))

    floor = float(model["floor"])
    threshold = float(model["threshold"])
    floor_u = int(np.sum(p[unknown] < floor))
    floor_k = int(np.sum(p[known_mask] < floor))
    dist_u = int(np.sum(dist[unknown] > threshold))
    dist_k = int(np.sum(dist[known_mask] > threshold))
    review_u = int(np.sum(np.isin(statuses[unknown], ["unfamiliar_review", "ambiguous"])))
    review_k = int(np.sum(np.isin(statuses[known_mask], ["unfamiliar_review", "ambiguous"])))

    leak_groups = sum(1 for g in set(group) if len(set(s[group == g])) > 1)
    held_out_overlap = sorted(set(y[u]) & set(y[tr]))

    return {
        "task": task,
        "provenance": "historical_evaluation",
        "source_artifacts": [f"{task}_features.npz", f"{task}_model.npz", f"{task}_metrics.json"],
        "metadata": DATASET_PROVENANCE[task],
        "classes": labels,
        "held_out": sorted(set(y[u].tolist())),
        "leakage_audit": {
            "groups_crossing_splits": leak_groups,
            "held_out_overlap_with_train": held_out_overlap,
        },
        "splits": {
            "train": int(tr.sum()),
            "validation": int(val.sum()),
            "proxy": int(proxy.sum()),
            "test_known": int(test.sum()),
            "test_unfamiliar": int(u.sum()),
        },
        "thresholds": {
            "floor": round(floor, 4),
            "distance_threshold": round(threshold, 4),
            "margin": round(float(model["margin"]), 4),
        },
        "metrics": {
            # Legacy keys preserved for existing frontend compatibility
            "task": task,
            "proxy": int(proxy.sum()),
            "train": int(tr.sum()),
            "validation": int(val.sum()),
            "test_known": int(test.sum()),
            "test_unfamiliar": int(u.sum()),
            "held_out": sorted(set(y[u].tolist())),
            "closed_macro_f1": macro_f1,
            "distance_auroc": dist_auroc,
            "confidence_auroc": conf_auroc,
            "distance_unfamiliar_flagged": dist_u,
            "distance_known_flagged": dist_k,
            "confidence_unfamiliar_flagged": floor_u,
            "confidence_known_flagged": floor_k,
            # Extended evaluation metrics
            "closed_accuracy": round(acc, 4),
            "closed_macro_precision": round(macro_p, 4),
            "closed_macro_recall": round(macro_r, 4),
            "confidence_pr_auc": round(conf_pr_auc, 4),
            "distance_pr_auc": round(dist_pr_auc, 4),
            "any_review_unfamiliar_flagged": review_u,
            "any_review_known_flagged": review_k,
            "unknown_tpr_any_review": round(review_u / max(1, int(unknown.sum())), 4),
            "known_fpr_any_review": round(review_k / max(1, int(known_mask.sum())), 4),
            "matches_saved_metrics": (
                abs(macro_f1 - float(saved_metrics.get("closed_macro_f1", macro_f1))) < 1e-6
                and abs(conf_auroc - float(saved_metrics.get("confidence_auroc", conf_auroc))) < 1e-6
            ),
        },
        "confusion_matrix": {
            "labels": labels,
            "matrix": cm,
        },
    }


def build_overview() -> dict[str, Any]:
    tasks_out = []
    for task in TASKS:
        computed = compute_task_metrics(task)
        preds = load_predictions_csv(task)
        clusters = load_clusters_csv(task) if task in CLUSTER_TASKS else ()
        status_counts = Counter(r.get("status", "unknown") for r in preds)
        unique_clusters = {r["cluster"] for r in clusters if r.get("cluster") not in (None, "-1")}
        unassigned = sum(1 for r in clusters if r.get("cluster") == "-1")

        tasks_out.append(
            {
                "task": task,
                "provenance": "historical_evaluation",
                "capability": DATASET_PROVENANCE[task]["capability"],
                "classes": computed["classes"],
                "floor": computed["thresholds"]["floor"],
                "threshold": computed["thresholds"]["distance_threshold"],
                "margin": computed["thresholds"]["margin"],
                "metrics": computed["metrics"],
                "prediction_count": len(preds),
                "status_counts": dict(status_counts),
                "cluster_summary": {
                    "queued": len(clusters),
                    "groups": len(unique_clusters),
                    "unassigned": unassigned,
                },
            }
        )

    return {
        "provenance": "historical_evaluation",
        "tasks": tasks_out,
        "limitations": (
            "Exploratory baseline evaluated on cached feature sets (ESC-50, Caltech Camera Traps, UCI Anuran Calls). "
            "Model reliability varies sharply across modalities: audio macro-F1 ≈ 0.93, image ≈ 0.72, frog ≈ 0.49. "
            "Image and frog models produce high false-positive review rates on known samples. "
            "The frog model accepts 22 pre-extracted MFCC features only — not raw audio. "
            "Scores are not probabilities of species discovery; unfamiliar flags require expert review."
        ),
    }


def get_predictions(task: str, limit: int = 200, status_filter: str | None = None) -> dict[str, Any]:
    rows = load_predictions_csv(task)
    if status_filter:
        filtered = [r for r in rows if r.get("status") == status_filter]
    else:
        filtered = list(rows)
    return {
        "task": task,
        "provenance": "cached_predictions",
        "total": len(filtered),
        "returned": min(len(filtered), limit),
        "rows": filtered[:limit],
    }


def get_unknowns(task: str, limit: int = 200) -> dict[str, Any]:
    rows = load_predictions_csv(task)
    flagged = [r for r in rows if r.get("status") in ("unfamiliar_review", "ambiguous", "uncertain")]
    return {
        "task": task,
        "provenance": "cached_predictions",
        "total": len(flagged),
        "returned": min(len(flagged), limit),
        "note": "Observations flagged for expert review from historical evaluation — not confirmed new species.",
        "rows": flagged[:limit],
    }


def get_distribution(task: str) -> dict[str, Any]:
    rows = load_predictions_csv(task)
    truth_counts = Counter(r.get("truth", "unknown") for r in rows)
    pred_counts = Counter(r.get("closest_prediction", "unknown") for r in rows)
    status_counts = Counter(r.get("status", "unknown") for r in rows)
    split_counts = Counter(r.get("split", "unknown") for r in rows)
    return {
        "task": task,
        "provenance": "cached_predictions",
        "total_evaluation_rows": len(rows),
        "by_truth": dict(truth_counts),
        "by_predicted_class": dict(pred_counts),
        "by_status": dict(status_counts),
        "by_split": dict(split_counts),
    }


def get_clusters(task: str) -> dict[str, Any]:
    rows = load_clusters_csv(task)
    preds = {r["source"]: r for r in load_predictions_csv(task)}
    enriched = []
    for row in rows:
        p = preds.get(row["file"], {})
        enriched.append(
            {
                "file": row["file"],
                "cluster": int(row["cluster"]),
                "independent_sources": int(row["independent_sources"]),
                "truth": p.get("truth", "unknown"),
                "split": p.get("split", "unknown"),
                "status": p.get("status", "unfamiliar_review"),
                "closest_prediction": p.get("closest_prediction", ""),
                "score": float(p["score"]) if p.get("score") else None,
                "distance": float(p["distance"]) if p.get("distance") else None,
            }
        )
    return {
        "task": task,
        "provenance": "cached_predictions",
        "note": "DBSCAN cosine clustering (eps=0.45, min_samples=2) of queued evaluation items. -1 = unassigned.",
        "rows": enriched,
    }
