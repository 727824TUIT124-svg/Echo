"""
Acoustic Signal Intelligence engine:
- Real signal quality metrics (RMS, peak, clipping, ZCR, SNR estimate, spectral centroid/flatness)
- Segment-level temporal consistency analysis
- Two-stage environmental-noise vs. biological-fauna pre-gate utilities
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

BIOLOGICAL_CLASSES = frozenset({"cow", "dog", "frog", "rooster", "cat", "crow"})
ENVIRONMENTAL_NOISE_CLASSES = frozenset({"rain", "wind", "thunderstorm", "engine"})


def analyze_audio_quality(samples: np.ndarray, sample_rate: int = 16000) -> dict[str, Any]:
    """Compute real acoustic signal-quality & spectral features for a mono float32 waveform."""
    x = np.asarray(samples, dtype=np.float64)
    if not len(x):
        return {"valid": False, "reason": "empty_waveform"}

    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    clipping_fraction = float(np.mean(np.abs(x) >= 0.99))
    zcr = float(np.mean(np.abs(np.diff(np.sign(x))) > 0)) if len(x) > 1 else 0.0

    # Frame-based SNR estimate (90th percentile frame RMS vs 10th percentile noise floor RMS)
    frame_len = max(256, int(0.05 * sample_rate))
    n_frames = len(x) // frame_len
    if n_frames >= 4:
        frames = x[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        noise_floor = float(np.percentile(frame_rms, 10)) + 1e-8
        sig_level = float(np.percentile(frame_rms, 90)) + 1e-8
        snr_db = float(20.0 * np.log10(sig_level / noise_floor))
    else:
        snr_db = 0.0

    # Spectral centroid & flatness (Wiener entropy)
    if len(x) >= 512:
        win = x[: min(len(x), sample_rate * 10)]
        mag = np.abs(np.fft.rfft(win * np.hanning(len(win)))) + 1e-12
        power = mag * mag
        freqs = np.fft.rfftfreq(len(win), d=1.0 / sample_rate)
        spectral_centroid_hz = float(np.sum(freqs * mag) / np.sum(mag))
        spectral_flatness = float(np.exp(np.mean(np.log(power))) / np.mean(power))
    else:
        spectral_centroid_hz = 0.0
        spectral_flatness = 0.0

    if peak < 1e-4:
        quality_flag = "near_silent"
    elif clipping_fraction > 0.05:
        quality_flag = "clipped"
    elif snr_db < 3.0 and spectral_flatness > 0.45:
        quality_flag = "noisy_broadband"
    else:
        quality_flag = "acceptable"

    return {
        "valid": True,
        "duration_s": round(len(x) / float(sample_rate), 3),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "clipping_fraction": round(clipping_fraction, 5),
        "zero_crossing_rate": round(zcr, 5),
        "estimated_snr_db": round(snr_db, 2),
        "snr_method": "p90_p10_frame_rms_proxy",
        "spectral_centroid_hz": round(spectral_centroid_hz, 1),
        "spectral_flatness": round(spectral_flatness, 4),
        "quality_flag": quality_flag,
    }


def evaluate_temporal_consistency(segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure agreement and confidence stability across sequential audio segments."""
    if not segments:
        return {"segment_count": 0, "dominant_class": None, "agreement_ratio": 0.0, "switches": 0}
    labels = [str(s.get("predicted_class", s.get("closest_prediction", "unknown"))) for s in segments]
    counts = Counter(labels)
    dom_label, dom_count = counts.most_common(1)[0]
    switches = sum(1 for a, b in zip(labels[:-1], labels[1:]) if a != b)
    return {
        "segment_count": len(segments),
        "dominant_class": dom_label,
        "agreement_ratio": round(dom_count / len(labels), 4),
        "class_switches": switches,
        "temporally_consistent": (dom_count / len(labels)) >= 0.67,
    }
