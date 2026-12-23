from pathlib import Path
from typing import Any

import numpy as np
from sklearn.preprocessing import normalize

from backend.models.registry import registry
from backend.schemas.responses import build_decision_record
from backend.services.preprocessing import decode_audio_file, preprocess_image_bytes, waveform_envelope
from backend.utils.config import (
    AUDIO_MIN_WINDOW_SAMPLES,
    AUDIO_SAMPLE_RATE,
    AUDIO_WINDOW_SAMPLES,
    EMPTY_LABEL,
    NOISE_LABELS,
)


def score_features(model: dict[str, np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact mathematical equivalent of original train.scores(m, x):
    returns (predicted_labels, top_scores, top2_gaps, min_centroid_distances, probs_matrix).
    """
    x_norm = normalize((np.atleast_2d(x).astype(np.float64) - model["center"]) / model["scale"])
    logits = x_norm @ model["W"].T + model["b"]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    order = probs.argsort(axis=1)
    top_label = model["classes"][order[:, -1]]
    top_prob = probs.max(axis=1)
    sorted_p = np.sort(probs, axis=1)
    gap = top_prob - sorted_p[:, -2]
    centroid_dist = 1.0 - (x_norm @ model["centroids"].T).max(axis=1)
    return top_label, top_prob, gap, centroid_dist, probs


def _top_k_classes(classes: np.ndarray, prob_row: np.ndarray, k: int = 3) -> list[dict[str, Any]]:
    idx = np.argsort(prob_row)[::-1][:k]
    return [{"class": str(classes[i]), "score": round(float(prob_row[i]), 4)} for i in idx]


def decide_batch(model: dict[str, np.ndarray], x: np.ndarray) -> list[dict[str, Any]]:
    labels, probs, gaps, dists, prob_matrix = score_features(model, x)
    floor = float(model["floor"])
    threshold = float(model["threshold"])
    margin_thr = float(model["margin"])
    out: list[dict[str, Any]] = []
    for idx, (label, prob, gap, dist) in enumerate(zip(labels, probs, gaps, dists)):
        if prob < floor:
            status = "unfamiliar_review"
        elif dist > threshold or gap < margin_thr:
            status = "ambiguous"
        elif str(label) in NOISE_LABELS:
            status = "noise"
        elif str(label) == EMPTY_LABEL:
            status = "empty_frame"
        else:
            status = "known"
        out.append(
            build_decision_record(
                status=status,
                closest_prediction=str(label),
                score=float(prob),
                distance=float(dist),
                margin=float(gap),
                score_floor=floor,
                threshold=threshold,
                margin_threshold=margin_thr,
                extra={
                    "top_matches": _top_k_classes(model["classes"], prob_matrix[idx], k=3),
                    "novelty_method": "msp_centroid_margin",
                    "inference_mode": "production_baseline_msp_centroid_margin",
                    "is_experimental": False,
                },
            )
        )
    return out


def _aggregate_audio_segments(segments: list[dict[str, Any]]) -> dict[str, Any]:
    if not segments:
        return {}
    # Weighted by segment duration so short trailing fragments don't dominate clip summary
    weights = np.array([max(0.1, float(s["end"]) - float(s["start"])) for s in segments], dtype=np.float64)
    total_w = float(weights.sum())
    mean_conf = float(np.sum(np.array([s["confidence"] for s in segments]) * weights) / total_w)
    mean_dist = float(np.sum(np.array([s["distance"] for s in segments]) * weights) / total_w)
    review_count = sum(1 for s in segments if s["requires_review"])

    class_weight: dict[str, float] = {}
    for s, w in zip(segments, weights):
        lbl = s["predicted_class"]
        class_weight[lbl] = class_weight.get(lbl, 0.0) + float(w)
    leading_class = max(class_weight.items(), key=lambda kv: kv[1])[0]

    # Pick dominant clip status conservatively
    statuses = {s["status"] for s in segments}
    if review_count == len(segments):
        agg_status = "unfamiliar_review" if "unfamiliar_review" in statuses else "ambiguous"
    elif review_count > 0:
        agg_status = "ambiguous"
    elif "known" in statuses:
        agg_status = "known"
    elif "noise" in statuses:
        agg_status = "noise"
    else:
        agg_status = segments[0]["status"]

    return {
        "status": agg_status,
        "predicted_class": leading_class,
        "mean_confidence": round(mean_conf, 4),
        "mean_distance": round(mean_dist, 4),
        "mean_novelty_score": round(max(0.0, min(1.0, 1.0 - mean_conf)), 4),
        "segments_total": len(segments),
        "segments_requiring_review": review_count,
        "requires_review": review_count > 0,
    }


def predict_audio_file(path: Path, filename: str) -> dict[str, Any]:
    samples = decode_audio_file(path)
    model = registry.get_classifier("audio")
    segments: list[dict[str, Any]] = []

    for i in range(0, len(samples), AUDIO_WINDOW_SAMPLES):
        seg = samples[i : i + AUDIO_WINDOW_SAMPLES]
        padded = np.pad(seg, (0, max(0, AUDIO_MIN_WINDOW_SAMPLES - len(seg))))
        emb = registry.run_encoder("audio", ["output_1"], {"waveform": padded.astype(np.float32)})[0].mean(axis=0)
        rec = decide_batch(model, emb)[0]
        rec["start"] = round(i / AUDIO_SAMPLE_RATE, 2)
        rec["end"] = round((i + len(seg)) / AUDIO_SAMPLE_RATE, 2)
        if len(seg) < AUDIO_MIN_WINDOW_SAMPLES or float(np.max(np.abs(seg))) < 1e-4:
            rec["status"] = "ambiguous"
            rec["requires_review"] = True
            rec["explanation"] = (
                "Window is shorter than 1.0 s or near-silent (< 1e-4 peak amplitude); marked ambiguous for review."
            )
        segments.append(rec)

    return {
        "file": filename,
        "modality": "audio",
        "provenance": "live_inference",
        "duration_s": round(len(samples) / float(AUDIO_SAMPLE_RATE), 2),
        "sample_rate": AUDIO_SAMPLE_RATE,
        "waveform": waveform_envelope(samples, bins=160),
        "clip_summary": _aggregate_audio_segments(segments),
        "results": segments,
    }


def predict_image_bytes(data: bytes, filename: str) -> dict[str, Any]:
    tensor, dims = preprocess_image_bytes(data)
    model = registry.get_classifier("image")
    emb = registry.run_encoder("image", None, {"pixel_values": tensor})[0][0, 0]
    rec = decide_batch(model, emb)[0]
    return {
        "file": filename,
        "modality": "image",
        "provenance": "live_inference",
        "duration_s": None,
        "waveform": None,
        "image_dimensions": dims,
        "results": [rec],
    }


def predict_frog_features(features: list[float]) -> dict[str, Any]:
    """
    Run genuine inference on the original UCI Anuran 22-feature classifier.
    Does NOT accept arbitrary audio files.
    """
    model = registry.get_classifier("frog")
    vec = np.asarray(features, dtype=np.float64)
    rec = decide_batch(model, vec)[0]
    return {
        "modality": "frog_features",
        "capability": "tabular_feature_vector_only",
        "provenance": "live_inference",
        "note": (
            "The bundled frog model consumes 22 pre-extracted ordered UCI Anuran MFCC features only. "
            "It does not perform direct species identification from arbitrary uploaded audio."
        ),
        "results": [rec],
    }
