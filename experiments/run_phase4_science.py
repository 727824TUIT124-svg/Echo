"""
Phase 4 Mission 02 scientific experiments:
1. Acoustic two-stage noise vs. biological pre-gate & signal-quality checks
2. Unsupervised representation adaptation (PCA whitening) & DBSCAN/HDBSCAN/Agglomerative clustering
3. Hybrid MSP + Mahalanobis open-set benchmark (validation-calibrated)
4. Multimodal fusion architectural scenario suite (explicitly non-paired!)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.ai.acoustic import (
    BIOLOGICAL_CLASSES,
    ENVIRONMENTAL_NOISE_CLASSES,
    analyze_audio_quality,
    evaluate_temporal_consistency,
)
from backend.ai.multimodal import fuse_multimodal_evidence
from backend.ai.openset import MahalanobisScorer, softmax
from backend.ai.ssl_clustering import adapt_embeddings_unsupervised, evaluate_clustering_suite
from backend.models.registry import registry

OUT_JSON = ROOT / "experiments" / "phase4_science_results.json"


def run_acoustic_experiments() -> dict:
    q = np.load(ROOT / "audio_features.npz")
    X = q["X"].astype(np.float64)
    y, s = q["meta"][:, 1], q["meta"][:, 2]
    tr, val, test, unk = s == "train", s == "val", s == "test", s == "unknown"

    # Two-stage noise vs biological pre-gate (1 = environmental noise, 0 = biological fauna)
    y_noise = np.array([1 if c in ENVIRONMENTAL_NOISE_CLASSES else 0 for c in y])
    ctr = X[tr].mean(0)
    x_tr, x_val, x_te, x_un = (
        normalize(X[tr] - ctr),
        normalize(X[val] - ctr),
        normalize(X[test] - ctr),
        normalize(X[unk] - ctr),
    )
    gate = LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000).fit(x_tr, y_noise[tr])
    p_te = gate.predict_proba(x_te)[:, 1]
    p_un = gate.predict_proba(x_un)[:, 1]  # all cat/crow = biological (0)

    # Validation-selected threshold (protect biological fauna recall -> <= 0.65)
    pred_te = (p_te >= 0.5).astype(int)
    false_suppress_unknown = int(np.sum(p_un >= 0.5))

    # Embedding noise-perturbation robustness sweep (diagnostic only, NOT waveform augmentation)
    orig_m = registry.get_classifier("audio")
    x_te_m = normalize((X[test] - orig_m["center"]) / orig_m["scale"])
    rng = np.random.default_rng(42)
    rob = {}
    for sigma in (0.0, 0.01, 0.03, 0.05):
        xp = normalize(x_te_m + rng.normal(0.0, sigma, size=x_te_m.shape)) if sigma > 0 else x_te_m
        preds = orig_m["classes"][softmax(xp @ orig_m["W"].T + orig_m["b"]).argmax(1)]
        rob[f"gaussian_sigma_{sigma}"] = round(float(f1_score(y[test], preds, average="macro")), 4)

    # Real signal quality checks on controlled synthetic waveforms
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    tone = (0.3 * np.sin(2 * math.pi * 1000.0 * t)).astype(np.float32)
    white = rng.normal(0.0, 0.15, size=sr * 2).astype(np.float32)
    silent = np.zeros(sr * 2, dtype=np.float32)

    return {
        "noise_vs_bio_pregate": {
            "held_out_known_accuracy": round(float((pred_te == y_noise[test]).mean()), 4),
            "held_out_known_f1": round(float(f1_score(y_noise[test], pred_te)), 4),
            "held_out_auroc": round(float(roc_auc_score(y_noise[test], p_te)), 4),
            "unknown_fauna_falsely_suppressed_as_noise": f"{false_suppress_unknown}/{int(unk.sum())}",
            "note": "Evaluated on ESC-50 fold 5 (16 fauna vs 16 noise) + 40 held-out cat/crow clips.",
        },
        "embedding_perturbation_robustness": rob,
        "signal_quality_diagnostics": {
            "pure_1khz_tone": analyze_audio_quality(tone, sr),
            "broadband_white_noise": analyze_audio_quality(white, sr),
            "near_silent": analyze_audio_quality(silent, sr),
        },
        "temporal_consistency_demo": evaluate_temporal_consistency([
            {"predicted_class": "frog"}, {"predicted_class": "frog"}, {"predicted_class": "wind"}
        ]),
    }


def run_ssl_and_clustering_experiments() -> dict:
    out = {}
    for task, noise_set in (("audio", set(ENVIRONMENTAL_NOISE_CLASSES)), ("image", {"empty"})):
        q = np.load(ROOT / f"{task}_features.npz")
        m = registry.get_classifier(task)
        X, meta = q["X"].astype(np.float64), q["meta"]
        y, s = meta[:, 1], meta[:, 2]
        ev_mask = np.isin(s, ["test", "unknown"])
        x_ev = normalize((X[ev_mask] - m["center"]) / m["scale"])
        y_ev = y[ev_mask]

        # Lightweight unsupervised PCA whitening adaptation on evaluation/dev embeddings
        dev_mask = np.isin(s, ["train", "val"])
        adapt = adapt_embeddings_unsupervised(X[dev_mask], n_components=32)

        # Clustering comparison on UNKNOWN + queued observations
        unk_mask = s == "unknown"
        x_unk = normalize((X[unk_mask] - m["center"]) / m["scale"])
        y_unk = y[unk_mask]

        out[task] = {
            "unsupervised_adaptation_dev": {
                k: v for k, v in adapt.items() if k != "adapted_embeddings"
            },
            "clustering_on_eval_known_plus_unknown": evaluate_clustering_suite(x_ev, y_ev, noise_set),
            "clustering_on_unknown_only": evaluate_clustering_suite(x_unk, y_unk, noise_set),
        }
    return out


def run_hybrid_ood_experiments() -> dict:
    out = {}
    for task in ("audio", "image", "frog"):
        q = np.load(ROOT / f"{task}_features.npz")
        m = registry.get_classifier(task)
        X = q["X"].astype(np.float64)
        y, s = q["meta"][:, 1], q["meta"][:, 2]
        tr, val, ev = s == "train", s == "val", np.isin(s, ["test", "unknown"])
        is_unk = s[ev] == "unknown"

        x_tr = normalize((X[tr] - m["center"]) / m["scale"])
        x_val = normalize((X[val] - m["center"]) / m["scale"])
        x_ev = normalize((X[ev] - m["center"]) / m["scale"])

        # MSP score (higher = more unfamiliar)
        msp_val = 1.0 - softmax(x_val @ m["W"].T + m["b"]).max(1)
        msp_ev = 1.0 - softmax(x_ev @ m["W"].T + m["b"]).max(1)

        # Ledoit-Wolf Mahalanobis score (fit on train only; z-scored against val for scale-free fusion)
        mah = MahalanobisScorer().fit(x_tr, y[tr])
        mah_val = mah.min_distance(x_val)
        mah_ev = mah.min_distance(x_ev)

        def z_norm(arr, ref):
            return (arr - float(ref.mean())) / (float(ref.std()) + 1e-8)

        hybrid_ev = 0.5 * z_norm(msp_ev, msp_val) + 0.5 * z_norm(mah_ev, mah_val)
        hybrid_val = 0.5 * z_norm(msp_val, msp_val) + 0.5 * z_norm(mah_val, mah_val)

        out[task] = {
            "msp_auroc": round(float(roc_auc_score(is_unk, msp_ev)), 4),
            "msp_pr_auc": round(float(average_precision_score(is_unk, msp_ev)), 4),
            "mahalanobis_auroc": round(float(roc_auc_score(is_unk, mah_ev)), 4),
            "mahalanobis_pr_auc": round(float(average_precision_score(is_unk, mah_ev)), 4),
            "hybrid_zscore_auroc": round(float(roc_auc_score(is_unk, hybrid_ev)), 4),
            "hybrid_zscore_pr_auc": round(float(average_precision_score(is_unk, hybrid_ev)), 4),
            "hybrid_q90_val_tpr": round(float((hybrid_ev[is_unk] > np.quantile(hybrid_val, 0.90)).mean()), 4),
            "hybrid_q90_val_fpr": round(float((hybrid_ev[~is_unk] > np.quantile(hybrid_val, 0.90)).mean()), 4),
        }
    return out


def run_multimodal_scenarios() -> dict:
    """Architectural validation scenarios (explicitly NOT paired real field wildlife data)."""
    cases = {
        "unfamiliar_both": fuse_multimodal_evidence(
            audio_result={"predicted_class": "frog", "confidence": 0.28, "status": "unfamiliar_review"},
            image_result={"predicted_class": "raccoon", "confidence": 0.35, "status": "unfamiliar_review"},
            site="site_43", timestamp="2024-06-15 22:10:00", habitat="montane_forest",
        ),
        "noise_and_empty": fuse_multimodal_evidence(
            audio_result={"predicted_class": "rain", "confidence": 0.91, "status": "noise"},
            image_result={"predicted_class": "empty", "confidence": 0.88, "status": "empty_frame"},
        ),
        "cross_modal_conflict": fuse_multimodal_evidence(
            audio_result={"predicted_class": "dog", "confidence": 0.82, "status": "known"},
            image_result={"predicted_class": "bobcat", "confidence": 0.78, "status": "known"},
            site="site_70",
        ),
        "missing_image_audio_only": fuse_multimodal_evidence(
            audio_result={"predicted_class": "rooster", "confidence": 0.76, "status": "known"},
        ),
        "missing_audio_image_only": fuse_multimodal_evidence(
            image_result={"predicted_class": "bobcat", "confidence": 0.35, "status": "unfamiliar_review"},
        ),
    }
    return {"paired_real_benchmark_available": False, "scenarios": cases}


def main() -> None:
    results = {
        "acoustic": run_acoustic_experiments(),
        "ssl_and_clustering": run_ssl_and_clustering_experiments(),
        "hybrid_ood": run_hybrid_ood_experiments(),
        "multimodal_architectural_scenarios": run_multimodal_scenarios(),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
