import math
import unittest

import numpy as np

from backend.ai.explainability import (
    explain_audio_segments,
    explain_frog_prediction,
    explain_image_occlusion,
)
from backend.ai.lab import ModelLab
from backend.ai.openset import (
    LinearOpenSetModel,
    MahalanobisScorer,
    OpenSetConfig,
    free_energy,
    softmax,
)
from backend.models.registry import registry
from backend.services.preprocessing import preprocess_image_bytes
from backend.utils.config import ROOT_DIR


class TestOpenSetEngine(unittest.TestCase):
    def setUp(self):
        self.params = registry.get_classifier("frog")
        with np.load(ROOT_DIR / "frog_features.npz") as q:
            self.X = q["X"].astype(np.float64)
            self.y = q["meta"][:, 1]
            self.s = q["meta"][:, 2]

    def test_softmax_and_free_energy_math(self):
        logits = np.array([[2.0, 1.0, 0.1]])
        p = softmax(logits, temperature=1.0)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=10)
        e_low = float(free_energy(np.array([[10.0, 0.0, 0.0]]))[0])
        e_high = float(free_energy(np.array([[0.1, 0.0, 0.0]]))[0])
        self.assertGreater(e_high, e_low)  # Higher negative energy = more unfamiliar

    def test_all_six_novelty_methods_schema(self):
        tr = self.s == "train"
        base_x = self.X[:5]
        x_tr_norm = LinearOpenSetModel(
            self.params,
            OpenSetConfig("test", "frog", "msp", 0.5, 0.5, 0.1),
        ).transform(self.X[tr])
        mah = MahalanobisScorer().fit(x_tr_norm, self.y[tr])

        configs = [
            OpenSetConfig("v1", "frog", "msp", float(self.params["floor"]), float(self.params["threshold"]), float(self.params["margin"])),
            OpenSetConfig("v2", "frog", "temperature_msp", 0.5, float(self.params["threshold"]), float(self.params["margin"]), temperature=0.8),
            OpenSetConfig("v2", "frog", "class_specific_msp", 0.5, float(self.params["threshold"]), float(self.params["margin"]), class_floors={"AdenomeraAndre": 0.6}),
            OpenSetConfig("v1", "frog", "cosine_distance", 0.5, float(self.params["threshold"]), float(self.params["margin"])),
            OpenSetConfig("v2", "frog", "mahalanobis", 0.5, float(self.params["threshold"]), float(self.params["margin"]), novelty_threshold=7.37),
            OpenSetConfig("v2", "frog", "energy", 0.5, float(self.params["threshold"]), float(self.params["margin"]), novelty_threshold=-2.0),
        ]

        required_keys = {
            "predicted_class",
            "calibrated_confidence",
            "novelty_score",
            "novelty_method",
            "decision_threshold",
            "requires_review",
            "explanation",
            "model_version",
        }
        for cfg in configs:
            model = LinearOpenSetModel(self.params, cfg, mahalanobis=mah if cfg.novelty_method == "mahalanobis" else None)
            recs = model.predict_batch(base_x)
            self.assertEqual(len(recs), 5)
            for rec in recs:
                self.assertTrue(required_keys.issubset(rec.keys()))
                self.assertEqual(rec["novelty_method"], cfg.novelty_method)
                self.assertIn(rec["status"], ("known", "uncertain", "unfamiliar_review"))


class TestModelLab(unittest.TestCase):
    def test_catalog_contains_baselines_and_candidates_with_hashes(self):
        lab = ModelLab(ROOT_DIR)
        items = lab.catalog()
        ids = {i["id"] for i in items}
        self.assertTrue(
            {"audio_baseline_v1", "audio_candidate_v2", "image_baseline_v1", "image_candidate_v2", "frog_baseline_v1", "frog_candidate_v2_svc"}.issubset(ids)
        )
        for item in items:
            self.assertTrue(item["exists"], f"Missing artifact: {item['path']}")
            self.assertEqual(len(item["sha256"]), 64)

    def test_side_by_side_audio_comparison(self):
        lab = ModelLab(ROOT_DIR)
        with np.load(ROOT_DIR / "audio_features.npz") as q:
            emb = q["X"][0]
        cmp = lab.compare_audio_embedding(emb)
        self.assertEqual(cmp["baseline"]["model_version"], "audio_baseline_v1")
        self.assertEqual(cmp["candidate"]["model_version"], "audio_candidate_v2")
        self.assertEqual(cmp["baseline"]["predicted_class"], cmp["candidate"]["predicted_class"])


class TestExplainability(unittest.TestCase):
    def test_frog_exact_linear_attribution_sums_to_logit_shift(self):
        params = registry.get_classifier("frog")
        with np.load(ROOT_DIR / "frog_features.npz") as q:
            feat = q["X"][0].astype(float).tolist()
        exp = explain_frog_prediction(params, feat, top_k=22)
        self.assertEqual(exp["method"], "exact_linear_log_odds_attribution")
        self.assertEqual(len(exp["top_contributing_features"]), 22)
        cls_idx = params["classes"].tolist().index(exp["predicted_class"])
        contrib_sum = sum(f["log_odds_contribution"] for f in exp["top_contributing_features"])
        # Verify exact additive log-odds math: sum(x_norm * W[cls]) + b[cls] == logit
        xn = np.array([f["normalized_value"] for f in sorted(exp["top_contributing_features"], key=lambda r: r["mfcc_index"])])
        expected_logit = float(xn @ params["W"][cls_idx] + params["b"][cls_idx])
        self.assertAlmostEqual(contrib_sum + float(params["b"][cls_idx]), expected_logit, places=3)

    def test_audio_segment_explanation(self):
        sr = 16000
        t = np.linspace(0, 6.0, sr * 6, endpoint=False)
        samples = (0.3 * np.sin(2 * math.pi * 1000.0 * t)).astype(np.float32)
        segs = [
            {"start": 0.0, "end": 5.0, "predicted_class": "frog", "confidence": 0.72, "status": "known", "requires_review": False},
            {"start": 5.0, "end": 6.0, "predicted_class": "frog", "confidence": 0.35, "status": "unfamiliar_review", "requires_review": True},
        ]
        exp = explain_audio_segments(samples, sr, segs)
        self.assertEqual(exp["segment_count"], 2)
        # 1000 Hz pure tone should concentrate energy in mid band (500-2500 Hz)
        self.assertGreater(exp["timeline"][0]["spectral_energy"]["mid_500_2500hz"], 0.9)

    def test_image_occlusion_explanation_real_dinov2(self):
        img_path = ROOT_DIR / "frontend" / "public" / "assets" / "camera-trap-bobcat.jpg"
        if not img_path.exists() or not (ROOT_DIR / "dino.onnx").exists():
            self.skipTest("Sample image or dino.onnx unavailable")
        tensor, _ = preprocess_image_bytes(img_path.read_bytes())
        exp = explain_image_occlusion(
            tensor,
            registry.get_classifier("image"),
            lambda t: registry.run_encoder("image", None, {"pixel_values": t}),
            grid_size=2,  # fast 4-pass regression check
        )
        self.assertEqual(exp["grid_size"], 2)
        self.assertEqual(len(exp["normalized_heatmap"]), 2)
        self.assertGreaterEqual(exp["max_probability_drop"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
