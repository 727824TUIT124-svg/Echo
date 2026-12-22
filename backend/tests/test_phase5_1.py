import unittest

from backend.ai.ghost_population.ingestion import load_raw_ghost_data
from backend.ai.ghost_population.occupancy_model import fit_and_predict_occupancy
from backend.ai.ghost_population.preprocessing import clean_ghost_bundle
from backend.ai.ghost_population.trend_analysis import analyze_temporal_trends
from backend.ai.ghost_population.uncertainty import quantify_uncertainty
from backend.integrations.adaption.ghost_dataset import build_cal_ghost_reasoning_dataset
from backend.integrations.adaption.reasoning_adapter import EcologicalReasoningAdapter


class TestPhase51AuditFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_raw_ghost_data()
        cls.clean = clean_ghost_bundle(cls.raw)

    def test_detector_string_booleans_and_percentages_parsed(self):
        pr = self.clean.quality_report["parsing_reconciliation"]
        self.assertEqual(pr["reported_detection"]["bool_strings_parsed"], 213)
        self.assertEqual(pr["reported_detection"]["invalid_coerced_to_na"], 0)
        self.assertEqual(pr["reported_detection"]["final_missing_after_dedup"], 4702)
        self.assertEqual(pr["model_score"]["percent_strings_parsed"], 263)
        self.assertEqual(pr["model_score"]["invalid_coerced_to_na"], 0)
        self.assertEqual(pr["model_score"]["out_of_range_clipped_raw"], 200)
        self.assertEqual(pr["event_count"]["negative_clipped_raw"], 138)

        # Clipped ranges
        sc = self.clean.detector_outputs["model_score"].dropna()
        ec = self.clean.detector_outputs["event_count"].dropna()
        self.assertTrue(((sc >= 0.0) & (sc <= 1.0)).all())
        self.assertTrue((ec >= 0.0).all())

    def test_duration_flag_reconciliation(self):
        fl = self.clean.quality_report["flags_after_clean"]
        self.assertEqual(fl["surveys_invalid_duration"], 91)
        self.assertEqual(fl["surveys_zero_effort"], 519)
        self.assertEqual(fl["surveys_invalid_and_zero_overlap"], 76)
        self.assertEqual(fl["surveys_unique_affected_any"], 534)

    def test_primary_occupancy_model_avoids_double_counting(self):
        occ = fit_and_predict_occupancy(self.clean.observations)
        self.assertEqual(occ.best_model_name, "bayesian_detection_corrected")
        m = occ.cv_comparison["models"]
        self.assertLess(m["bayesian_detection_corrected"]["ece"], m["bayesian_score_enhanced"]["ece"])
        self.assertLess(m["bayesian_detection_corrected"]["log_loss"], m["bayesian_score_enhanced"]["log_loss"])

    def test_ghost_adaption_dataset_has_zero_duplicates(self):
        occ = fit_and_predict_occupancy(self.clean.observations)
        pu = quantify_uncertainty(occ.predictions_all)
        tr, _ = analyze_temporal_trends(pu)
        rows, val = build_cal_ghost_reasoning_dataset(pu, tr, self.clean.observations, self.clean.cal_sites, max_per_scenario=10)
        self.assertEqual(val["duplicate_prompts"], 0)
        self.assertTrue(val["all_cal_only"])
        self.assertEqual(val["blind_site_leakage_count"], 0)

    def test_reasoning_adapter_schema_and_offline_fallback(self):
        adapter = EcologicalReasoningAdapter()
        out = adapter.interpret_record(
            {
                "site_id": "SITE-002",
                "species_id": "SP01",
                "wave": "W3",
                "psi_prior": 0.62,
                "psi_corrected": 0.58,
                "mean_p_det": 0.14,
                "mean_effort_ratio": 0.42,
                "psi_entropy": 0.98,
                "delta_psi": -0.04,
                "delta_canopy": -0.02,
                "naive_det_rate": 0.0,
                "missing_modalities": ["camera"],
            },
            prefer_cloud=True,  # falls back safely offline when no key/endpoint
        )
        self.assertEqual(out["recommended_investigation_priority"], "high")
        self.assertEqual(out["observation_failure_risk"], "high")
        self.assertTrue(out["numerical_estimates_preserved"])
        self.assertIn("camera", " ".join(out["limitations"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
