"""Generate machine-readable `models_manifest.json` with SHA-256 hashes, shapes, provenance, and validation tier."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.utils.config import DATASET_PROVENANCE, ENCODER_SPECS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_npz_model(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        info = {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "keys": sorted(d.files),
            "shapes": {k: list(d[k].shape) for k in sorted(d.files)},
            "all_numeric_finite": all(
                bool(np.all(np.isfinite(d[k])))
                for k in d.files
                if np.issubdtype(d[k].dtype, np.number)
            ),
        }
        if "scale" in d.files:
            info["scale_strictly_positive"] = bool(np.all(d["scale"] > 0))
        if "classes" in d.files:
            info["classes"] = [str(c) for c in d["classes"].tolist()]
        for tk in ("floor", "threshold", "margin", "temperature"):
            if tk in d.files:
                val = float(d[tk])
                info[tk] = round(val, 6) if np.isfinite(val) else None
    return info


def main() -> None:
    classifiers = {}
    meta_specs = {
        "audio": {
            "file": "audio_model.npz",
            "role": "production_baseline",
            "promoted": True,
            "validation_method": "ESC-50 fold 5 untouched known test + held-out cat/crow unknown; outer 5-fold CV reported separately",
            "novelty_method": "msp_centroid_margin",
            "random_seed": None,
        },
        "image": {
            "file": "image_model.npz",
            "role": "production_baseline",
            "promoted": True,
            "validation_method": "Original sequence-disjoint split (11/50 sites overlap!) + site-disjoint 5-fold CV reported separately",
            "novelty_method": "msp_centroid_margin",
            "random_seed": None,
        },
        "frog": {
            "file": "frog_model.npz",
            "role": "production_baseline_tabular_only",
            "promoted": True,
            "validation_method": "UCI Anuran grouped by RecordID (1 recording/species in test; 22 ordered MFCC features only)",
            "novelty_method": "msp_centroid_margin",
            "random_seed": None,
        },
    }
    for task, spec in meta_specs.items():
        path = ROOT / spec["file"]
        classifiers[task] = {
            **spec,
            "provenance": DATASET_PROVENANCE[task],
            "artifact": inspect_npz_model(path),
        }

    candidates = {}
    cand_meta = {
        "audio_candidate_v2": {
            "file": "experiments/candidates/audio_model_candidate_v2.npz",
            "role": "experimental_candidate",
            "promoted": False,
            "decision_reason": "Temperature scaling (T=0.5743) improves ECE on known test, but q20 floor had raw-vs-scaled mismatch (0.5270 vs 0.7703); held back from promotion.",
        },
        "image_candidate_v2": {
            "file": "experiments/candidates/image_model_candidate_v2.npz",
            "role": "experimental_candidate",
            "promoted": False,
            "decision_reason": "Rejected due to degenerate infinite threshold at FPR<=20% cap on proxy validation.",
        },
        "frog_candidate_v2_svc": {
            "file": "experiments/candidates/frog_candidate_v2.joblib",
            "role": "experimental_candidate",
            "promoted": False,
            "decision_reason": "Experimental RBF-SVC evaluated via RecordID CV; baseline preserved unless untouched recording-level improvement is confirmed.",
        },
    }
    for cid, spec in cand_meta.items():
        path = ROOT / spec["file"]
        entry = dict(spec)
        if path.exists():
            entry["sha256"] = sha256_file(path)
            entry["bytes"] = path.stat().st_size
            if path.suffix == ".npz":
                entry["artifact"] = inspect_npz_model(path)
        else:
            entry["present"] = False
        candidates[cid] = entry

    encoders = {}
    for kind, spec in ENCODER_SPECS.items():
        path = ROOT / spec["filename"]
        encoders[kind] = {
            **spec,
            "present_locally": path.exists(),
            "local_sha256": sha256_file(path) if path.exists() else None,
            "sha256_match": (sha256_file(path) == spec["sha256"]) if path.exists() else None,
        }

    manifest = {
        "schema_version": "1.0.0",
        "api_framework": "Starlette (served via Uvicorn)",
        "production_classifiers": classifiers,
        "experimental_candidates": candidates,
        "external_encoders": encoders,
        "ghost_population": {
            "model_type": "Bayesian detection-corrected occupancy model (fold-specific imputation + site-grouped 5-fold CV)",
            "data_nature": "Supplied synthetic monitoring dataset (60 CAL sites, 60 BLIND sites; NOT real-world field accuracy)",
            "uncertainty_method": "heuristic_ensemble_spread_not_calibrated_ci",
            "loss_risk_method": "heuristic_marginal_product_not_transition_prob",
            "bootstrap_resampling_unit": "site_cluster",
            "milp_objective": "Heuristic stakeholder weights (0.45 info, 0.40 loss_risk_score, 0.15 obs_failure_risk)",
        },
        "adaption_ai": {
            "sdk_version": "0.21.0",
            "cloud_training_executed": False,
            "local_baseline_is_adaption_trained": False,
            "note": "No ADAPTION_API_KEY configured; cloud AutoScientist execution remains NOT EXECUTED.",
        },
    }

    out_path = ROOT / "models_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
