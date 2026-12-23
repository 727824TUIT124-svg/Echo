"""Regression tests covering every scientific & integrity fix in the final audit pass."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np
import pandas as pd

from backend.ai.ghost_population.ingestion import load_raw_ghost_data
from backend.ai.ghost_population.occupancy_model import (
    _aggregate_site_species_wave_table,
    site_cluster_bootstrap_ci,
)
from backend.ai.ghost_population.preprocessing import clean_ghost_bundle
from backend.ai.ghost_population.site_optimizer import optimize_verification_sites
from backend.ai.ghost_population.trend_analysis import analyze_temporal_trends
from backend.ai.ghost_population.uncertainty import UNCERTAINTY_METHOD, quantify_uncertainty
from backend.ai.multimodal import fuse_multimodal_evidence
from backend.integrations.adaption.training import train_local_reasoning_priority_baseline
from backend.models.registry import ModelRegistry, ModelUnavailableError
from backend.services.inference import decide_batch
from backend.utils.config import ROOT_DIR


def _synthetic_obs(rows: list[dict]) -> pd.DataFrame:
    defaults = {
        "region": "NORTH",
        "split": "CAL",
        "is_cal": True,
        "audit_cost": 2,
        "elevation_m": 100.0,
        "initial_canopy": 0.7,
        "initial_isolation": 0.2,
        "canopy_fraction": 0.7,
        "fragmentation": 0.2,
        "disturbance_index": 0.1,
        "water_availability": 0.5,
        "delta_canopy_fraction": 0.0,
        "delta_fragmentation": 0.0,
        "delta_disturbance_index": 0.0,
        "delta_water_availability": 0.0,
        "wave_num": 0,
        "guild": "bird",
        "conservation_weight": 3,
        "audio_suitability": 0.8,
        "camera_suitability": 0.5,
        "detector_missing": 0,
        "zero_effort": 0,
        "active_minutes_imputed": 60.0,
        "effort_ratio": 1.0,
        "noise_index": 0.1,
        "obstruction_index": 0.1,
        "rain_index": 0.0,
        "model_score": 0.5,
        "event_count": 1.0,
        "occupied": 1,
    }
    out = []
    for i, r in enumerate(rows):
        row = dict(defaults)
        row["survey_id"] = f"SRV-{i}"
        row.update(r)
        out.append(row)
    return pd.DataFrame(out)


class TestFinalAuditCorrections(unittest.TestCase):
    def test_zero_effort_positive_detection_excluded_from_naive_stats(self):
        obs = _synthetic_obs(
            [
                # Site A: 1 informative negative + 1 zero-effort FALSE positive
                {"site_id": "S1", "species_id": "SP1", "wave": "W0", "is_informative": 1, "reported_detection": 0.0},
                {"site_id": "S1", "species_id": "SP1", "wave": "W0", "is_informative": 0, "zero_effort": 1, "reported_detection": 1.0},
                # Site B: ALL uninformative (zero effort / missing) -> MUST remain NaN, never 0 absence
                {"site_id": "S2", "species_id": "SP1", "wave": "W0", "is_informative": 0, "zero_effort": 1, "reported_detection": 1.0},
                {"site_id": "S2", "species_id": "SP1", "wave": "W0", "is_informative": 0, "detector_missing": 1, "reported_detection": np.nan},
            ]
        )
        ssw = _aggregate_site_species_wave_table(obs).set_index("site_id")
        self.assertEqual(ssw.loc["S1", "n_informative"], 1)
        self.assertEqual(ssw.loc["S1", "n_det_pos"], 0.0)
        self.assertEqual(ssw.loc["S1", "naive_det_rate"], 0.0)
        self.assertEqual(ssw.loc["S1", "naive_any_det"], 0.0)

        self.assertEqual(ssw.loc["S2", "n_informative"], 0)
        self.assertTrue(pd.isna(ssw.loc["S2", "n_det_pos"]))
        self.assertTrue(pd.isna(ssw.loc["S2", "naive_det_rate"]))
        self.assertTrue(pd.isna(ssw.loc["S2", "naive_any_det"]))

    def test_preprocessing_preserves_missing_covariates_for_fold_imputer(self):
        raw = load_raw_ghost_data()
        clean = clean_ghost_bundle(raw)
        hab_missing_rows = clean.habitat[clean.habitat["habitat_any_missing"] == 1]
        self.assertGreater(len(hab_missing_rows), 0)
        hab_cols = ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]
        self.assertTrue(hab_missing_rows[hab_cols].isna().any(axis=1).all())

    def test_site_cluster_bootstrap_reproducible_and_handles_single_class(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        p = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
        g = np.array(["A", "A", "B", "B", "C", "C"])
        from sklearn.metrics import roc_auc_score

        r1 = site_cluster_bootstrap_ci(y, p, g, roc_auc_score, n_boot=100, seed=7)
        r2 = site_cluster_bootstrap_ci(y, p, g, roc_auc_score, n_boot=100, seed=7)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["resampling_unit"], "site_cluster")
        self.assertEqual(r1["n_clusters"], 3)
        self.assertGreater(r1["n_valid_boot"], 0)

        # Single-class input returns ci_95=None without crashing
        r_single = site_cluster_bootstrap_ci(np.zeros(4, dtype=int), p[:4], np.array(["A", "A", "B", "B"]), roc_auc_score, n_boot=20, seed=7)
        self.assertIsNone(r_single["ci_95"])
        self.assertEqual(r_single["n_valid_boot"], 0)

    def test_uncertainty_and_missing_wave_trend_classification(self):
        df = pd.DataFrame(
            [
                {
                    "site_id": "S1", "species_id": "SP1", "region": "NORTH", "split": "CAL", "is_cal": True,
                    "audit_cost": 2, "conservation_weight": 3, "guild": "bird", "wave": "W0",
                    "psi_corrected": 0.8, "psi_epistemic_std": 0.05, "naive_det_rate": np.nan,
                    "mean_p_det": 0.5, "canopy_fraction": 0.7, "disturbance_index": 0.1,
                    "fragmentation": 0.2, "n_informative": 0, "n_zero_effort": 5, "p_detect_at_least_once": 0.0,
                },
                {
                    "site_id": "S1", "species_id": "SP1", "region": "NORTH", "split": "CAL", "is_cal": True,
                    "audit_cost": 2, "conservation_weight": 3, "guild": "bird", "wave": "W3",
                    "psi_corrected": 0.1, "psi_epistemic_std": 0.05, "naive_det_rate": 0.0,
                    "mean_p_det": 0.5, "canopy_fraction": 0.7, "disturbance_index": 0.1,
                    "fragmentation": 0.2, "n_informative": 5, "n_zero_effort": 0, "p_detect_at_least_once": 0.9,
                },
            ]
        )
        pu = quantify_uncertainty(df)
        self.assertIn("psi_spread_low", pu.columns)
        self.assertNotIn("psi_ci_low", pu.columns)
        self.assertTrue((pu["uncertainty_interval_method"] == UNCERTAINTY_METHOD).all())

        tr, summary = analyze_temporal_trends(pu)
        self.assertEqual(tr.loc[0, "trend_class"], "insufficient_observations")
        self.assertTrue(pd.isna(tr.loc[0, "delta_naive"]))
        self.assertIn("loss_risk_score", tr.columns)
        self.assertEqual(summary["insufficient_observation_pairs"], 1)

    def test_milp_infeasibility_raises_clear_error(self):
        trends = pd.DataFrame(
            [
                {
                    "site_id": f"{r}-{i}", "species_id": "SP1", "region": r, "split": "CAL",
                    "audit_cost": 10, "conservation_weight": 3, "psi_entropy": 0.8,
                    "loss_risk_score": 0.4, "delta_pdet": -0.1, "trend_class": "likely_genuine_local_loss",
                    "high_uncertainty": 1, "psi_w3": 0.2,
                }
                for r in ("NORTH", "CENTRAL", "SOUTH")
                for i in (1, 2)
            ]
        )
        with self.assertRaises(ValueError):
            optimize_verification_sites(trends, budget=30, min_per_region=2)

    def test_production_inference_labels_active_method(self):
        model = {
            "classes": np.array(["a", "b"]),
            "center": np.zeros(4),
            "scale": np.ones(4),
            "W": np.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]),
            "b": np.zeros(2),
            "centroids": np.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]),
            "floor": np.array(0.5),
            "threshold": np.array(0.9),
            "margin": np.array(0.05),
        }
        rec = decide_batch(model, np.array([[2.0, 0.0, 0.0, 0.0]]))[0]
        self.assertEqual(rec["novelty_method"], "msp_centroid_margin")
        self.assertEqual(rec["inference_mode"], "production_baseline_msp_centroid_margin")
        self.assertFalse(rec["is_experimental"])

    def test_multimodal_never_claims_verified_paired_event(self):
        out = fuse_multimodal_evidence(
            audio_result={"predicted_class": "frog", "confidence": 0.8, "status": "known"},
            image_result={"predicted_class": "bobcat", "confidence": 0.8, "status": "known"},
            verified_same_event=True,
        )
        self.assertTrue(out["caller_asserted_same_event"])
        self.assertFalse(out["verified_same_event"])
        self.assertFalse(out["paired_event_validated"])
        self.assertFalse(out["fusion_score_is_calibrated_probability"])

    def test_registry_rejects_non_finite_or_non_positive_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            np.savez(
                td / "frog_model.npz",
                classes=np.array(["a", "b"]),
                center=np.zeros(2),
                scale=np.array([1.0, 0.0]),  # invalid zero scale!
                W=np.ones((2, 2)),
                b=np.zeros(2),
                centroids=np.ones((2, 2)),
                floor=np.array(0.5),
                threshold=np.array(0.5),
                margin=np.array(0.05),
            )
            reg = ModelRegistry(root_dir=td)
            with self.assertRaises(ModelUnavailableError):
                reg.get_classifier("frog")

    def test_adaption_local_baseline_uses_site_grouped_cv(self):
        rows = [
            {"prompt": f"site S{i} high risk loss {j}", "label_priority": "high" if i % 2 == 0 else "low", "site_id": f"S{i}", "scenario": f"sc_{i % 3}"}
            for i in range(6)
            for j in range(3)
        ]
        res = train_local_reasoning_priority_baseline(rows, seed=42)
        self.assertTrue(res["group_leakage_prevented"])
        self.assertIn("GroupKFold", res["cv_scheme"])
        self.assertIn("scenario_held_out_logo_cv", res)
        self.assertFalse(res["adaption_autoscientist_trained"])

    def test_all_project_json_files_strictly_valid(self):
        bad = []
        for p in sorted(ROOT_DIR.rglob("*.json")):
            if any(x in p.parts for x in ("node_modules", ".git", "dist", "legacy")):
                continue
            try:
                json.loads(
                    p.read_text(encoding="utf-8"),
                    parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-standard constant {c}")),
                )
            except Exception as exc:
                bad.append((str(p.relative_to(ROOT_DIR)), str(exc)))
        self.assertEqual(bad, [], f"Invalid JSON files found: {bad}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
