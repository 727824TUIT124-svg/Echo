import unittest

import pandas as pd

from backend.ai.ghost_population.detection_model import fit_detection_bias_model
from backend.ai.ghost_population.ingestion import load_raw_ghost_data
from backend.ai.ghost_population.occupancy_model import fit_and_predict_occupancy
from backend.ai.ghost_population.preprocessing import clean_ghost_bundle
from backend.ai.ghost_population.site_optimizer import (
    optimize_verification_sites,
    validate_verification_plan,
)
from backend.ai.ghost_population.trend_analysis import analyze_temporal_trends
from backend.ai.ghost_population.uncertainty import quantify_uncertainty
from backend.ai.ghost_population.validation import audit_raw_bundle
from backend.integrations.adaption.client import AdaptionUnavailableError, EchoTraceAdaptionClient
from backend.integrations.adaption.config import AdaptionConfig
from backend.integrations.adaption.ghost_dataset import build_cal_ghost_reasoning_dataset
from backend.utils.config import ROOT_DIR


class TestGhostPopulationPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_raw_ghost_data()
        cls.audit = audit_raw_bundle(cls.raw)
        cls.clean = clean_ghost_bundle(cls.raw)

    def test_raw_audit_detects_expected_anomalies(self):
        self.assertEqual(self.audit["cal_blind_verification"]["total_sites"], 120)
        self.assertEqual(self.audit["cal_blind_verification"]["cal_sites"], 60)
        self.assertEqual(self.audit["cal_blind_verification"]["blind_sites"], 60)
        self.assertEqual(self.audit["cal_blind_verification"]["overlap_cal_blind"], 0)
        self.assertGreater(self.audit["duplicates"]["surveys_survey_id"], 0)
        self.assertGreater(self.audit["duplicates"]["detector_survey_species"], 0)
        self.assertGreater(self.audit["duplicates"]["habitat_site_wave"], 0)
        self.assertGreater(self.audit["duration_anomalies"]["active_minutes_negative"], 0)
        self.assertGreater(self.audit["duration_anomalies"]["active_minutes_zero"], 0)
        self.assertGreater(self.audit["duration_anomalies"]["active_exceeds_scheduled"], 0)
        self.assertEqual(self.audit["join_integrity"]["detector_unmatched_survey_ids"], 0)

    def test_cleaning_preserves_missingness_and_blind_isolation(self):
        obs = self.clean.observations
        self.assertEqual(len(self.clean.surveys), 5760)
        self.assertEqual(len(self.clean.detector_outputs), 57600)
        self.assertEqual(len(self.clean.habitat), 480)
        # Missing detector outputs must NEVER be turned into 0 absence
        miss = obs[obs["detector_missing"] == 1]
        self.assertGreater(len(miss), 0)
        self.assertTrue(miss["reported_detection"].isna().all())
        self.assertTrue((miss["is_informative"] == 0).all())
        # Zero effort must be marked uninformative
        ze = obs[obs["zero_effort"] == 1]
        self.assertGreater(len(ze), 0)
        self.assertTrue((ze["is_informative"] == 0).all())
        # Clipped active minutes stay within [0, scheduled_minutes]
        s_valid = self.clean.surveys["active_minutes"].dropna()
        self.assertTrue((s_valid >= 0).all())
        self.assertTrue((s_valid <= self.clean.surveys.loc[s_valid.index, "scheduled_minutes"]).all())
        # Strict BLIND isolation: zero BLIND rows carry occupied labels
        self.assertEqual(int(obs.loc[~obs["is_cal"], "occupied"].notna().sum()), 0)

    def test_detection_and_occupancy_outperform_naive_baseline(self):
        det = fit_detection_bias_model(self.clean.observations)
        self.assertLess(det.cv_metrics["true_detection_p_y1_given_z1"]["ece"], 0.05)
        self.assertLess(det.cv_metrics["false_positive_p_y1_given_z0"]["ece"], 0.02)

        occ = fit_and_predict_occupancy(self.clean.observations)
        models = occ.cv_comparison["models"]
        # Bayesian corrected model must strongly beat naive baselines on Brier, LogLoss, and ROC-AUC
        self.assertLess(models["bayesian_detection_corrected"]["brier"], models["naive_any_detection"]["brier"])
        self.assertLess(models["bayesian_detection_corrected"]["log_loss"], models["naive_any_detection"]["log_loss"])
        self.assertGreater(models["bayesian_detection_corrected"]["roc_auc"], models["naive_any_detection"]["roc_auc"])
        self.assertGreater(models["bayesian_detection_corrected"]["roc_auc"], 0.90)
        # Verify site-cluster bootstrap metadata is explicitly recorded
        boot = models["bayesian_detection_corrected"]["roc_auc_bootstrap"]
        self.assertEqual(boot["resampling_unit"], "site_cluster")
        self.assertEqual(boot["n_clusters"], 60)
        self.assertGreater(boot["n_valid_boot"], 0)

        # Verify exported BLIND_SITE_PREDICTIONS.csv has zero occupied column & exactly 60*10*4 = 2400 rows
        blind_csv = ROOT_DIR / "experiments" / "ghost_population" / "BLIND_SITE_PREDICTIONS.csv"
        self.assertTrue(blind_csv.exists())
        bdf = pd.read_csv(blind_csv)
        self.assertEqual(len(bdf), 2400)
        self.assertNotIn("occupied", bdf.columns)
        self.assertEqual(bdf["site_id"].nunique(), 60)
        self.assertEqual(len(set(bdf["site_id"]) & self.clean.cal_sites), 0)

    def test_trends_uncertainty_and_milp_constraints(self):
        occ = fit_and_predict_occupancy(self.clean.observations)
        pu = quantify_uncertainty(occ.predictions_all)
        self.assertTrue(((pu["psi_spread_low"] >= 0.0) & (pu["psi_spread_high"] <= 1.0)).all())
        self.assertTrue((pu["psi_spread_high"] >= pu["psi_spread_low"]).all())
        self.assertTrue((pu["uncertainty_interval_method"] == "heuristic_ensemble_spread_not_calibrated_ci").all())

        trends, summary = analyze_temporal_trends(pu)
        self.assertEqual(summary["total_site_species_pairs"], 1200)
        self.assertIn("loss_risk_score", trends.columns)
        self.assertNotIn("loss_probability", trends.columns)
        self.assertIn("likely_genuine_local_loss", summary["overall_trend_counts"])

        sel, rep = optimize_verification_sites(trends, budget=30, min_per_region=2)
        check = validate_verification_plan(sel, budget=30, min_per_region=2)
        self.assertTrue(check["feasible"])
        self.assertLessEqual(check["total_cost"], 30)
        self.assertEqual(check["duplicate_sites"], 0)
        self.assertTrue(check["all_regions_meet_min"])
        self.assertGreater(rep["optimized_total_utility"], rep["naive_baseline"]["total_utility"])
        self.assertIn("weight_sensitivity", rep)
        self.assertIn("random_feasible_200", rep["baselines"])

        # CAL-only Adaption dataset must contain zero BLIND sites
        rows, val = build_cal_ghost_reasoning_dataset(pu, trends, self.clean.observations, self.clean.cal_sites, max_per_scenario=4)
        self.assertTrue(val["all_cal_only"])
        self.assertEqual(val["blind_site_leakage_count"], 0)
        self.assertGreaterEqual(len(val["by_scenario"]), 10)

    def test_adaption_offline_fallback(self):
        client = EchoTraceAdaptionClient(
            AdaptionConfig(
                api_key_present=False,
                base_url=None,
                default_training_method="instruction",
                max_iterations=2,
                target_win_rate=0.8,
                estimate_only=True,
                timeout_s=30.0,
            )
        )
        self.assertFalse(client.is_configured())
        with self.assertRaises(AdaptionUnavailableError):
            client.upload_dataset(ROOT_DIR / "README.md")


if __name__ == "__main__":
    unittest.main(verbosity=2)
