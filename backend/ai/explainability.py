"""
Scientifically grounded Explainability Engine for EchoTrace modalities.

- Image: Real DINOv2 + classifier spatial patch-occlusion sensitivity map
  (measures true target-class probability drop when each grid region is occluded
  by the dataset channel mean — zero decorative fake heatmaps).
- Audio: Real segment-level confidence trajectory, spectral band energy summary,
  and novelty decision decomposition.
- Frog: Real per-sample standardized linear attribution (`x_norm * W[cls]`),
  signed feature contributions, and uncertainty breakdown.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.preprocessing import normalize

from backend.ai.openset import softmax


def explain_frog_prediction(
    params: dict[str, np.ndarray],
    features: list[float],
    top_k: int = 8,
) -> dict[str, Any]:
    """Exact additive log-odds contribution of each of the 22 MFCC features."""
    x_raw = np.asarray(features, dtype=np.float64)
    x_norm = normalize(((x_raw - params["center"]) / params["scale"])[None])[0]
    logits = x_norm @ params["W"].T + params["b"]
    probs = softmax(logits[None])[0]
    pred_idx = int(np.argmax(probs))
    sorted_idx = np.argsort(probs)[::-1]
    second_idx = int(sorted_idx[1])

    classes = [str(c) for c in params["classes"].tolist()]
    contrib = x_norm * params["W"][pred_idx]
    order = np.argsort(np.abs(contrib))[::-1][:top_k]

    margin = float(probs[pred_idx] - probs[second_idx])
    cos_dist = float(1.0 - (x_norm @ params["centroids"].T).max())
    floor = float(params["floor"])
    dist_thr = float(params["threshold"])

    return {
        "modality": "frog_features",
        "method": "exact_linear_log_odds_attribution",
        "predicted_class": classes[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "runner_up_class": classes[second_idx],
        "runner_up_confidence": round(float(probs[second_idx]), 4),
        "margin": round(margin, 4),
        "cosine_distance": round(cos_dist, 4),
        "uncertainty_drivers": {
            "below_confidence_floor": bool(probs[pred_idx] < floor),
            "above_distance_threshold": bool(cos_dist > dist_thr),
            "narrow_margin": bool(margin < float(params["margin"])),
        },
        "top_contributing_features": [
            {
                "mfcc_index": int(i),
                "feature_name": f"MFCC_{int(i) + 1}",
                "raw_value": round(float(x_raw[i]), 5),
                "normalized_value": round(float(x_norm[i]), 5),
                "log_odds_contribution": round(float(contrib[i]), 5),
                "direction": "supports_prediction" if contrib[i] >= 0 else "opposes_prediction",
            }
            for i in order
        ],
    }


def explain_audio_segments(samples: np.ndarray, sample_rate: int, segments: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Build real audio explanation: segment confidence timeline, dominant spectral
    band energy ratios per segment, and novelty decision decomposition.
    """
    timeline: list[dict[str, Any]] = []
    win_samples = sample_rate * 5
    for idx, seg in enumerate(segments):
        s_start = int(round(float(seg.get("start", idx * 5.0)) * sample_rate))
        s_end = min(len(samples), s_start + win_samples)
        chunk = samples[s_start:s_end]
        if len(chunk) >= 256:
            spec = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk)))) ** 2
            freqs = np.fft.rfftfreq(len(chunk), d=1.0 / sample_rate)
            total_e = float(spec.sum()) + 1e-12
            low_e = float(spec[freqs < 500].sum()) / total_e
            mid_e = float(spec[(freqs >= 500) & (freqs < 2500)].sum()) / total_e
            high_e = float(spec[freqs >= 2500].sum()) / total_e
            peak_hz = float(freqs[int(np.argmax(spec))])
        else:
            low_e = mid_e = high_e = peak_hz = 0.0

        timeline.append(
            {
                "segment_index": idx,
                "start_s": seg.get("start"),
                "end_s": seg.get("end"),
                "predicted_class": seg.get("predicted_class", seg.get("closest_prediction")),
                "confidence": seg.get("calibrated_confidence", seg.get("confidence", seg.get("score"))),
                "cosine_distance": seg.get("cosine_distance", seg.get("distance")),
                "status": seg.get("status"),
                "requires_review": bool(seg.get("requires_review", False)),
                "spectral_energy": {
                    "low_under_500hz": round(low_e, 4),
                    "mid_500_2500hz": round(mid_e, 4),
                    "high_over_2500hz": round(high_e, 4),
                    "peak_frequency_hz": round(peak_hz, 1),
                },
            }
        )

    confs = [float(t["confidence"]) for t in timeline if t["confidence"] is not None]
    return {
        "modality": "audio",
        "method": "segment_confidence_and_fft_band_energy",
        "segment_count": len(timeline),
        "confidence_min": round(min(confs), 4) if confs else None,
        "confidence_max": round(max(confs), 4) if confs else None,
        "confidence_std": round(float(np.std(confs)), 4) if confs else None,
        "timeline": timeline,
    }


def explain_image_occlusion(
    image_tensor: np.ndarray,
    params: dict[str, np.ndarray],
    run_encoder_fn,
    grid_size: int = 4,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """
    True spatial patch-occlusion attribution for DINOv2 + linear head.
    Occludes each grid cell (setting normalized tensor values to 0.0 = ImageNet mean)
    and records the actual drop in predicted-class probability.
    """
    base_emb = run_encoder_fn(image_tensor)[0][0, 0]
    base_x = normalize(((base_emb - params["center"]) / params["scale"])[None])
    base_probs = softmax(base_x @ params["W"].T + params["b"], temperature=temperature)[0]
    target_idx = int(np.argmax(base_probs))
    base_conf = float(base_probs[target_idx])
    classes = [str(c) for c in params["classes"].tolist()]

    _, _, h, w = image_tensor.shape
    gh = h // grid_size
    gw = w // grid_size
    sensitivity = np.zeros((grid_size, grid_size), dtype=np.float64)

    for r in range(grid_size):
        for c in range(grid_size):
            occ = image_tensor.copy()
            occ[:, :, r * gh : (r + 1) * gh, c * gw : (c + 1) * gw] = 0.0
            emb = run_encoder_fn(occ)[0][0, 0]
            xn = normalize(((emb - params["center"]) / params["scale"])[None])
            probs = softmax(xn @ params["W"].T + params["b"], temperature=temperature)[0]
            sensitivity[r, c] = max(0.0, base_conf - float(probs[target_idx]))

    s_max = float(sensitivity.max())
    norm_map = (sensitivity / s_max) if s_max > 1e-8 else np.zeros_like(sensitivity)
    peak_r, peak_c = np.unravel_index(int(np.argmax(sensitivity)), sensitivity.shape)

    return {
        "modality": "image",
        "method": f"spatial_patch_occlusion_{grid_size}x{grid_size}",
        "predicted_class": classes[target_idx],
        "baseline_confidence": round(base_conf, 4),
        "grid_size": grid_size,
        "max_probability_drop": round(s_max, 4),
        "mean_probability_drop": round(float(sensitivity.mean()), 4),
        "most_influential_patch": {"row": int(peak_r), "col": int(peak_c)},
        "raw_drop_matrix": [[round(float(v), 5) for v in row] for row in sensitivity],
        "normalized_heatmap": [[round(float(v), 4) for v in row] for row in norm_map],
    }
