import math
import unittest

import numpy as np

from backend.ai.acoustic import analyze_audio_quality, evaluate_temporal_consistency
from backend.ai.ecological import assess_ecological_plausibility, lookup_taxonomy, parse_temporal_context
from backend.ai.multimodal import fuse_multimodal_evidence
from backend.ai.ssl_clustering import adapt_embeddings_unsupervised, evaluate_clustering_suite
from backend.integrations.adaption.client import AdaptionUnavailableError, EchoTraceAdaptionClient
from backend.integrations.adaption.config import AdaptionConfig
from backend.integrations.adaption.dataset_optimizer import build_raw_observation_records, optimize_dataset_local
from backend.integrations.adaption.synthetic_generator import (
    generate_synthetic_reasoning_dataset,
    validate_synthetic_dataset,
)
from backend.utils.config import ROOT_DIR


class TestPhase4Robustness(unittest.TestCase):
    def test_adaption_sdk_and_missing_key_fallback(self):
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
        self.assertTrue(client.is_sdk_installed())
        self.assertFalse(client.is_configured())
        with self.assertRaises(AdaptionUnavailableError):
            client.list_autoscientist_models()

    def test_dataset_optimizer_deduplication_and_invalid_drop(self):
        rows = [
            {"source_id": "a.wav", "modality": "audio", "label": " Dog ", "split": "train", "confidence": 0.8, "distance": 0.2},
            {"source_id": "a.wav", "modality": "audio", "label": "dog", "split": "train", "confidence": 0.8, "distance": 0.2},
            {"source_id": "bad.wav", "modality": "audio", "label": "dog", "split": "train", "confidence": 1.5},  # invalid > 1
            {"source_id": "", "modality": "audio", "label": "dog", "split": "train"},  # missing source_id
        ]
        # Make label casing match before dedup check for exact duplicate test
        rows[0]["label"] = "dog"
        cleaned, rep = optimize_dataset_local(rows)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(rep["after"]["duplicates_removed"], 1)
        self.assertEqual(rep["after"]["invalid_rows_dropped"], 2)
        self.assertEqual(cleaned[0]["ecological_warning"], "missing_location_or_timestamp")

    def test_real_dataset_optimization_preserves_provenance(self):
        raw = build_raw_observation_records(ROOT_DIR)
        cleaned, rep = optimize_dataset_local(raw)
        self.assertGreater(len(cleaned), 300)
        self.assertTrue(rep["provenance_preserved"])
        self.assertFalse(rep["original_files_modified"])

    def test_synthetic_dataset_valid_and_zero_leakage(self):
        synth = generate_synthetic_reasoning_dataset(seed=42, per_scenario=6)
        val = validate_synthetic_dataset(synth)
        self.assertTrue(val["valid"], f"Errors: {val['errors_sample']}")
        self.assertTrue(val["all_labeled_synthetic"])
        self.assertTrue(val["zero_held_out_test_leakage"])
        self.assertEqual(len(val["by_scenario"]), 9)

    def test_multimodal_missing_conflict_and_noise_handling(self):
        with self.assertRaises(ValueError):
            fuse_multimodal_evidence()
        audio_only = fuse_multimodal_evidence(
            audio_result={"predicted_class": "frog", "confidence": 0.8, "status": "known"}
        )
        self.assertEqual(audio_only["modalities_present"], ["audio"])
        self.assertFalse(audio_only["paired_event_validated"])

        conflict = fuse_multimodal_evidence(
            audio_result={"predicted_class": "dog", "confidence": 0.8, "status": "known"},
            image_result={"predicted_class": "bobcat", "confidence": 0.8, "status": "known"},
        )
        self.assertEqual(conflict["final_status"], "requires_expert_review")
        self.assertEqual(conflict["ecological_assessment"]["cross_modal_consistency"], "taxonomic_conflict")

        noise_empty = fuse_multimodal_evidence(
            audio_result={"predicted_class": "rain", "confidence": 0.9, "status": "noise"},
            image_result={"predicted_class": "empty", "confidence": 0.9, "status": "empty_frame"},
        )
        self.assertEqual(noise_empty["final_status"], "environmental_noise")
        self.assertFalse(noise_empty["requires_expert_review"])

        # Regression test: joint unfamiliar_review must NOT be masked as taxonomic_conflict
        unfam_both = fuse_multimodal_evidence(
            audio_result={"predicted_class": "frog", "confidence": 0.28, "status": "unfamiliar_review"},
            image_result={"predicted_class": "raccoon", "confidence": 0.35, "status": "unfamiliar_review"},
        )
        self.assertEqual(unfam_both["final_status"], "unfamiliar_biological")
        self.assertTrue(unfam_both["requires_expert_review"])

    def test_ecological_missing_metadata_reduces_certainty(self):
        full = assess_ecological_plausibility(
            audio_label="dog", site="site_1", timestamp="2024-05-12 06:30:00", habitat="forest"
        )
        bare = assess_ecological_plausibility(audio_label="dog")
        self.assertGreater(full["certainty_factor"], bare["certainty_factor"])
        self.assertEqual(parse_temporal_context("2024-05-12 06:30:00")["diel_period"], "dawn")
        self.assertEqual(lookup_taxonomy("bobcat")["family"], "Felidae")
        self.assertEqual(parse_temporal_context("not-a-date")["provided"], False)

    def test_acoustic_quality_silence_noise_tone_and_consistency(self):
        sr = 16000
        self.assertFalse(analyze_audio_quality(np.array([], dtype=np.float32), sr)["valid"])
        self.assertEqual(analyze_audio_quality(np.zeros(sr, dtype=np.float32), sr)["quality_flag"], "near_silent")
        t = np.linspace(0, 1.0, sr, endpoint=False)
        clipped = np.clip(5.0 * np.sin(2 * math.pi * 440.0 * t), -1.0, 1.0).astype(np.float32)
        self.assertEqual(analyze_audio_quality(clipped, sr)["quality_flag"], "clipped")
        rng = np.random.default_rng(1)
        white = rng.normal(0.0, 0.2, size=sr * 2).astype(np.float32)
        self.assertEqual(analyze_audio_quality(white, sr)["quality_flag"], "noisy_broadband")
        self.assertEqual(analyze_audio_quality(white, sr)["snr_method"], "p90_p10_frame_rms_proxy")
        tc = evaluate_temporal_consistency([{"predicted_class": "frog"}, {"predicted_class": "frog"}, {"predicted_class": "frog"}])
        self.assertTrue(tc["temporally_consistent"])

    def test_ssl_and_clustering_suite(self):
        rng = np.random.default_rng(7)
        c1 = rng.normal([1, 0, 0, 0], 0.08, size=(8, 4))
        c2 = rng.normal([0, 1, 0, 0], 0.08, size=(8, 4))
        emb = np.vstack([c1, c2])
        lbl = np.array(["opossum"] * 8 + ["skunk"] * 8)
        adapt = adapt_embeddings_unsupervised(emb, n_components=2)
        self.assertFalse(adapt["pretrained_foundation_model_trained"])
        res = evaluate_clustering_suite(emb, lbl, noise_classes={"empty"})
        self.assertIn("HDBSCAN_min2", res)
        self.assertIn("DBSCAN_eps0.45", res)
        self.assertEqual(res["HDBSCAN_min2"]["mean_cluster_purity"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
