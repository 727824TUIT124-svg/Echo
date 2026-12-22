import asyncio
import io
import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import train as original_train
from backend.api import app as api_app
from backend.models.registry import ModelRegistry, ModelUnavailableError, registry
from backend.services.analytics import (
    build_overview,
    compute_task_metrics,
    get_clusters,
    get_distribution,
    get_predictions,
    get_unknowns,
)
from backend.services.inference import (
    decide_batch,
    predict_audio_file,
    predict_frog_features,
    predict_image_bytes,
    score_features,
)
from backend.utils.config import ROOT_DIR
from backend.utils.validation import (
    ValidationError,
    safe_filename,
    validate_audio_upload,
    validate_frog_features,
    validate_image_upload,
    validate_limit,
)


def _make_sine_wav_bytes(duration_s: float = 2.0, freq: float = 440.0, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    n = int(duration_s * sr)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            sample = int(12000 * math.sin(2.0 * math.pi * freq * (i / sr)))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class TestValidationAndSecurity(unittest.TestCase):
    def test_safe_filename_strips_traversal(self):
        self.assertEqual(safe_filename("../../etc/passwd"), "passwd")
        self.assertEqual(safe_filename("..\\..\\secret.wav"), "secret.wav")
        self.assertEqual(safe_filename(""), "upload")

    def test_validate_limit_bounds(self):
        self.assertEqual(validate_limit(None, default=50), 50)
        self.assertEqual(validate_limit("25"), 25)
        with self.assertRaises(ValidationError):
            validate_limit("abc")
        with self.assertRaises(ValidationError):
            validate_limit("0")
        with self.assertRaises(ValidationError):
            validate_limit("999999")

    def test_validate_audio_magic_and_type(self):
        wav = _make_sine_wav_bytes(duration_s=0.5)
        name, ext = validate_audio_upload("bird.wav", wav, "audio/wav")
        self.assertEqual((name, ext), ("bird.wav", ".wav"))
        with self.assertRaises(ValidationError):
            validate_audio_upload("fake.wav", b"NOT_A_REAL_WAV_FILE", "audio/wav")
        with self.assertRaises(ValidationError):
            validate_audio_upload("script.exe", wav, "audio/wav")

    def test_validate_image_magic_and_type(self):
        img_path = ROOT_DIR / "frontend" / "public" / "assets" / "camera-trap-bobcat.jpg"
        if not img_path.exists():
            self.skipTest("Sample bobcat JPEG missing")
        data = img_path.read_bytes()
        name, ext = validate_image_upload("bobcat.jpg", data, "image/jpeg")
        self.assertEqual((name, ext), ("bobcat.jpg", ".jpg"))
        with self.assertRaises(ValidationError):
            validate_image_upload("fake.jpg", b"not a jpeg header at all", "image/jpeg")

    def test_validate_frog_features(self):
        valid = validate_frog_features({"features": [0.1] * 22})
        self.assertEqual(len(valid), 22)
        with self.assertRaises(ValidationError):
            validate_frog_features({"features": [0.1] * 21})
        with self.assertRaises(ValidationError):
            validate_frog_features({"features": [float("nan")] * 22})
        with self.assertRaises(ValidationError):
            validate_frog_features({"features": [True] * 22})
        with self.assertRaises(ValidationError):
            validate_frog_features({})


class TestModelRegistryAndParity(unittest.TestCase):
    def test_registry_loads_all_models_and_encoders(self):
        health = registry.health()
        self.assertTrue(health["ok"])
        self.assertTrue(all(health["models"].values()))
        self.assertTrue(health["encoders"]["audio"], "yam.onnx must be initialized")
        self.assertTrue(health["encoders"]["image"], "dino.onnx must be initialized")

    def test_missing_model_dir_fails_gracefully(self):
        with tempfile.TemporaryDirectory() as td:
            empty_reg = ModelRegistry(root_dir=Path(td))
            with self.assertRaises(ModelUnavailableError):
                empty_reg.get_classifier("audio")
            with self.assertRaises(ModelUnavailableError):
                empty_reg.get_encoder("audio")

    def test_scoring_and_decision_parity_with_original_train(self):
        for task in ("audio", "image", "frog"):
            with np.load(ROOT_DIR / f"{task}_model.npz") as orig_m, np.load(ROOT_DIR / f"{task}_features.npz") as q:
                X = q["X"][:25].astype(np.float64)
                oy, op, og, od = original_train.scores(orig_m, X)
                ny, np_prob, ng, nd, _ = score_features(registry.get_classifier(task), X)
                np.testing.assert_array_equal(oy, ny)
                np.testing.assert_allclose(op, np_prob, atol=1e-12)
                np.testing.assert_allclose(og, ng, atol=1e-12)
                np.testing.assert_allclose(od, nd, atol=1e-12)

                o_dec = original_train.decide(orig_m, X)
                n_dec = decide_batch(registry.get_classifier(task), X)
                for od_item, nd_item in zip(o_dec, n_dec):
                    self.assertEqual(od_item["status"], nd_item["status"])
                    self.assertEqual(od_item["closest_prediction"], nd_item["closest_prediction"])
                    self.assertEqual(od_item["score"], nd_item["score"])
                    self.assertEqual(od_item["distance"], nd_item["distance"])
                    self.assertIn("requires_review", nd_item)
                    self.assertIn("novelty_score", nd_item)
                    self.assertIn("explanation", nd_item)


class TestRealInference(unittest.TestCase):
    def test_audio_real_yamnet_inference(self):
        if not (ROOT_DIR / "yam.onnx").exists():
            self.skipTest("yam.onnx weights unavailable")
        wav_bytes = _make_sine_wav_bytes(duration_s=6.0, freq=520.0)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test_tone.wav"
            p.write_bytes(wav_bytes)
            res = predict_audio_file(p, "test_tone.wav")
        self.assertEqual(res["modality"], "audio")
        self.assertEqual(res["provenance"], "live_inference")
        self.assertEqual(len(res["results"]), 2)  # 6s -> 5s + 1s windows
        self.assertIn("clip_summary", res)
        self.assertGreater(len(res["waveform"]), 10)
        for seg in res["results"]:
            self.assertIn("predicted_class", seg)
            self.assertIn("novelty_score", seg)
            self.assertIn("top_matches", seg)

    def test_audio_invalid_file_raises_validation_error(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "corrupt.wav"
            p.write_bytes(b"RIFF\x00\x00\x00\x00WAVEjunk")
            with self.assertRaises(ValidationError):
                predict_audio_file(p, "corrupt.wav")

    def test_image_real_dinov2_inference(self):
        if not (ROOT_DIR / "dino.onnx").exists():
            self.skipTest("dino.onnx weights unavailable")
        img_path = ROOT_DIR / "frontend" / "public" / "assets" / "camera-trap-bobcat.jpg"
        if not img_path.exists():
            self.skipTest("Sample bobcat JPEG missing")
        res = predict_image_bytes(img_path.read_bytes(), "camera-trap-bobcat.jpg")
        self.assertEqual(res["modality"], "image")
        self.assertEqual(res["provenance"], "live_inference")
        self.assertEqual(len(res["results"]), 1)
        self.assertEqual(res["results"][0]["predicted_class"], "bobcat")
        self.assertIn("image_dimensions", res)

    def test_image_corrupt_bytes_rejected(self):
        with self.assertRaises(ValidationError):
            predict_image_bytes(b"\xff\xd8\xff\xe0corruptjpegdata", "bad.jpg")

    def test_frog_real_feature_inference(self):
        with np.load(ROOT_DIR / "frog_features.npz") as q:
            sample = q["X"][0].astype(float).tolist()
        res = predict_frog_features(sample)
        self.assertEqual(res["modality"], "frog_features")
        self.assertEqual(res["capability"], "tabular_feature_vector_only")
        self.assertEqual(res["provenance"], "live_inference")
        self.assertEqual(len(res["results"]), 1)
        self.assertIn("predicted_class", res["results"][0])


class TestAnalyticsAndApiHandlers(unittest.TestCase):
    def test_metrics_reproduce_saved_json(self):
        for task in ("audio", "image", "frog"):
            m = compute_task_metrics(task)
            self.assertEqual(m["provenance"], "historical_evaluation")
            self.assertTrue(m["metrics"]["matches_saved_metrics"], f"{task} mismatch with saved JSON")
            self.assertEqual(m["leakage_audit"]["groups_crossing_splits"], 0)
            self.assertEqual(m["leakage_audit"]["held_out_overlap_with_train"], [])
            self.assertEqual(len(m["confusion_matrix"]["matrix"]), len(m["classes"]))

    def test_overview_unknowns_distribution_clusters(self):
        ov = build_overview()
        self.assertEqual(ov["provenance"], "historical_evaluation")
        self.assertEqual(len(ov["tasks"]), 3)
        for task in ("audio", "image", "frog"):
            preds = get_predictions(task, limit=10)
            self.assertEqual(preds["provenance"], "cached_predictions")
            self.assertLessEqual(len(preds["rows"]), 10)
            unk = get_unknowns(task, limit=10)
            self.assertTrue(all(r["status"] in ("unfamiliar_review", "ambiguous", "uncertain") for r in unk["rows"]))
            dist = get_distribution(task)
            self.assertGreater(dist["total_evaluation_rows"], 0)
        for task in ("audio", "image"):
            cl = get_clusters(task)
            self.assertEqual(cl["provenance"], "cached_predictions")
            self.assertGreater(len(cl["rows"]), 0)

    def test_handler_status_codes_and_schemas(self):
        async def run():
            h = await api_app.health(None)
            self.assertEqual(h.status_code, 200)
            h_json = json.loads(h.body)
            self.assertTrue(h_json["ok"])

            bad_task = await api_app.metrics(SimpleNamespace(path_params={"task": "nonexistent"}))
            self.assertEqual(bad_task.status_code, 404)

            bad_limit = await api_app.predictions(
                SimpleNamespace(path_params={"task": "audio"}, query_params={"limit": "not_an_int"})
            )
            self.assertEqual(bad_limit.status_code, 400)

            frog_cluster = await api_app.clusters(SimpleNamespace(path_params={"task": "frog"}))
            self.assertEqual(frog_cluster.status_code, 404)

            # Empty body on predict/frog -> 400
            class FakeReq:
                def __init__(self, body_bytes: bytes):
                    self._body = body_bytes

                async def body(self):
                    return self._body

            bad_frog = await api_app.predict_frog(FakeReq(b'{"features":[1,2]}'))
            self.assertEqual(bad_frog.status_code, 400)

            with np.load(ROOT_DIR / "frog_features.npz") as q:
                sample = q["X"][0].astype(float).tolist()
            ok_frog = await api_app.predict_frog(FakeReq(json.dumps({"features": sample}).encode()))
            self.assertEqual(ok_frog.status_code, 200)
            self.assertEqual(json.loads(ok_frog.body)["capability"], "tabular_feature_vector_only")

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main(verbosity=2)
