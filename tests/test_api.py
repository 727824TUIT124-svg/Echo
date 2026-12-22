import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _make_wav_bytes(freq: float = 440.0, duration: float = 2.0, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    samples = (0.3 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def _make_png_bytes(color=(30, 120, 60)) -> bytes:
    im = Image.new("RGB", (256, 256), color=color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_models_status(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    m = client.get("/models/status")
    assert m.status_code == 200
    data = m.json()
    assert data["classifiers"]["audio"]["available"] is True
    assert data["classifiers"]["image"]["available"] is True
    assert data["classifiers"]["frog"]["available"] is True


def test_upload_validation_rejects_invalid_extension(client):
    r = client.post(
        "/analyze/audio",
        files={"file": ("bad.txt", b"not audio", "text/plain")},
    )
    assert r.status_code == 400

    r2 = client.post(
        "/analyze/image",
        files={"file": ("bad.wav", b"not image", "audio/wav")},
    )
    assert r2.status_code == 400


def test_species_and_metrics_endpoints(client):
    sp = client.get("/species")
    assert sp.status_code == 200
    assert len(sp.json()) >= 8

    met = client.get("/metrics")
    assert met.status_code == 200
    assert "audio" in met.json()
    assert "image" in met.json()
    assert "frog" in met.json()


def test_benchmark_and_stress_test(client):
    r = client.post("/benchmark", json={"task": "audio", "stress_test": "noise", "intensity": 0.3})
    assert r.status_code == 200
    body = r.json()
    assert "baseline" in body
    assert "stressed" in body
    assert 0.0 <= body["baseline"]["closed_macro_f1"] <= 1.0


def test_metadata_tabular_ingestion_and_missing_metadata(client):
    r = client.post(
        "/analyze/metadata",
        json={
            "rows": [
                {"custom_col": "site_alpha", "notes": "Surprise challenge row without coordinates"},
            ]
        },
    )
    assert r.status_code == 200
    assert r.json()["ingested"] == 1


def test_settings_persistence(client):
    r = client.get("/settings")
    assert r.status_code == 200
    orig_eps = r.json()["clustering_eps"]

    upd = client.put("/settings", json={"clustering_eps": 0.52})
    assert upd.status_code == 200
    assert upd.json()["clustering_eps"] == 0.52

    # Restore
    client.put("/settings", json={"clustering_eps": orig_eps})


def test_clusters_endpoint(client):
    r = client.get("/clusters?modality=audio&method=pca")
    assert r.status_code == 200
    assert len(r.json()["points"]) > 0


def test_real_audio_and_image_e2e_challenge_and_multimodal(client):
    wav_bytes = _make_wav_bytes(freq=880.0, duration=2.0)
    r_aud = client.post(
        "/analyze/audio",
        files={"file": ("test_tone.wav", wav_bytes, "audio/wav")},
        data={"metadata": json.dumps({"station_id": "NILGIRI-01", "habitat": "Montane Shola", "latitude": 11.41, "longitude": 76.69})},
    )
    assert r_aud.status_code == 200
    aud = r_aud.json()
    assert aud["modality"] == "audio"
    assert aud["decision"] in (
        "KNOWN_SPECIES",
        "UNFAMILIAR_BIOLOGICAL_CANDIDATE",
        "ENVIRONMENTAL_NOISE",
        "AMBIGUOUS_OBSERVATION",
    )
    assert len(aud["hypotheses"]) == 7

    # Duplicate upload check
    r_dup = client.post(
        "/analyze/audio",
        files={"file": ("test_tone_dup.wav", wav_bytes, "audio/wav")},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["is_duplicate"] is True

    # Challenge Prediction on audio
    r_ch_aud = client.post("/challenge", json={"observation_id": aud["id"]})
    assert r_ch_aud.status_code == 200
    assert len(r_ch_aud.json()["variants"]) >= 3

    # Real PNG image upload
    png_bytes = _make_png_bytes()
    r_img = client.post(
        "/analyze/image",
        files={"file": ("test_frame.png", png_bytes, "image/png")},
        data={"metadata": json.dumps({"station_id": "NILGIRI-01", "latitude": 11.41, "longitude": 76.69})},
    )
    assert r_img.status_code == 200
    img = r_img.json()
    assert img["modality"] == "image"

    # Challenge Prediction on image
    r_ch_img = client.post("/challenge", json={"observation_id": img["id"]})
    assert r_ch_img.status_code == 200
    assert len(r_ch_img.json()["variants"]) == 4

    # Multimodal late-fusion
    r_mm = client.post("/analyze/multimodal", json={"observation_ids": [aud["id"], img["id"]], "notes": "Co-located station"})
    assert r_mm.status_code == 200
    assert set(r_mm.json()["modalities_present"]) == {"audio", "image"}

