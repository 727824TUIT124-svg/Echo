import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from scipy import signal as scipy_signal
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import normalize

from backend.config import DEFAULT_SETTINGS, NOISE_LABELS, ROOT_DIR

# Optional soundfile/librosa for audio decoding fallback when ffmpeg is absent
try:
    import soundfile as sf
except Exception:
    sf = None

try:
    import librosa
except Exception:
    librosa = None

try:
    import umap
except Exception:
    umap = None


DECISION_MAP = {
    "known": "KNOWN_SPECIES",
    "unfamiliar_review": "UNFAMILIAR_BIOLOGICAL_CANDIDATE",
    "noise": "ENVIRONMENTAL_NOISE",
    "ambiguous": "AMBIGUOUS_OBSERVATION",
    "empty_frame": "EMPTY_FRAME",
}


class ModelRegistry:
    """Loads and caches existing starter-kit NPZ classifiers and ONNX encoders."""

    def __init__(self):
        self._models: Dict[str, Dict[str, np.ndarray]] = {}
        self._encoders: Dict[str, Any] = {}
        self._encoder_errors: Dict[str, str] = {}

    def get_classifier(self, task: str) -> Dict[str, np.ndarray]:
        if task not in self._models:
            path = ROOT_DIR / f"{task}_model.npz"
            if not path.exists():
                raise FileNotFoundError(f"Classifier model file not found: {path}")
            npz = np.load(path, allow_pickle=False)
            self._models[task] = {k: npz[k] for k in npz.files}
        return self._models[task]

    def get_encoder_status(self) -> Dict[str, Any]:
        status = {}
        for kind, filename in [("audio", "yam.onnx"), ("image", "dino.onnx")]:
            local_path = ROOT_DIR / filename
            loaded = kind in self._encoders
            status[kind] = {
                "filename": filename,
                "cached_locally": local_path.exists(),
                "loaded": loaded,
                "error": self._encoder_errors.get(kind),
            }
        # Check optional upgrades
        status["perch"] = {"available": False, "note": "Optional upgrade (not installed)"}
        status["bioclip"] = {"available": False, "note": "Optional upgrade (not installed)"}
        status["megadetector"] = {"available": False, "note": "Optional upgrade (OpenCV saliency fallback active for candidate crops)"}
        return status

    def get_onnx_encoder(self, kind: str):
        if kind in self._encoders:
            return self._encoders[kind]
        import onnxruntime as ort

        filename = "yam.onnx" if kind == "audio" else "dino.onnx"
        local_path = ROOT_DIR / filename
        if not local_path.exists():
            # Try starter kit's features.encoder(kind) which downloads & verifies SHA-256 if online
            try:
                old_cwd = os.getcwd()
                os.chdir(ROOT_DIR)
                import features
                sess = features.encoder(kind)
                self._encoders[kind] = sess
                return sess
            except Exception as e:
                self._encoder_errors[kind] = str(e)
                raise RuntimeError(
                    f"ONNX encoder '{filename}' is not cached locally and could not be loaded: {e}. "
                    f"Run `python -c \"from features import encoder; encoder('audio'); encoder('image')\"` while online."
                )
            finally:
                os.chdir(old_cwd)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        sess = ort.InferenceSession(str(local_path), opts, providers=["CPUExecutionProvider"])
        self._encoders[kind] = sess
        return sess


REGISTRY = ModelRegistry()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_audio(path: Path, max_seconds: float = 300.0) -> Tuple[np.ndarray, int]:
    """Decode audio to 16kHz mono float32 using ffmpeg, with soundfile/librosa fallback."""
    sr_target = 16000
    try:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path.resolve()),
            "-t",
            str(int(max_seconds)),
            "-ac",
            "1",
            "-ar",
            str(sr_target),
            "-f",
            "f32le",
            "-",
        ]
        raw = subprocess.check_output(cmd, stderr=subprocess.PIPE)
        x = np.frombuffer(raw, dtype="<f4").copy()
        if len(x) > 0:
            return x, sr_target
    except Exception:
        pass

    # Fallback: soundfile or librosa
    if sf is not None:
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
            if sr != sr_target:
                if librosa is not None:
                    mono = librosa.resample(mono, orig_sr=sr, target_sr=sr_target)
                else:
                    num = int(len(mono) * sr_target / sr)
                    mono = scipy_signal.resample(mono, num).astype(np.float32)
            max_samples = int(max_seconds * sr_target)
            return mono[:max_samples].astype(np.float32), sr_target
        except Exception:
            pass

    if librosa is not None:
        mono, _ = librosa.load(str(path), sr=sr_target, mono=True, duration=max_seconds)
        return mono.astype(np.float32), sr_target

    raise RuntimeError("Could not decode audio: ffmpeg failed and soundfile/librosa fallback unavailable or corrupt file.")


def embed_audio_waveform(x: np.ndarray) -> np.ndarray:
    sess = REGISTRY.get_onnx_encoder("audio")
    padded = np.pad(x, (0, max(0, 16000 - len(x))))
    emb = sess.run(["output_1"], {"waveform": padded.astype("float32")})[0].mean(axis=0)
    return emb.astype(np.float32)


def embed_image_pil(im: Image.Image) -> np.ndarray:
    sess = REGISTRY.get_onnx_encoder("image")
    resized = im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    arr = (np.asarray(resized) / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    inp = arr.transpose(2, 0, 1)[None].astype("float32")
    emb = sess.run(None, {"pixel_values": inp})[0][0, 0]
    return emb.astype(np.float32)


def score_embedding(
    model: Dict[str, np.ndarray],
    x: np.ndarray,
    settings: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Score a single embedding using the exact starter-kit logistic regression + centroid distance math."""
    cfg = {**DEFAULT_SETTINGS, **(settings or {})}
    x2d = np.atleast_2d(x).astype(float)
    xn = normalize((x2d - model["center"]) / model["scale"])
    z = xn @ model["W"].T + model["b"]
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    probs = p[0]
    order = np.argsort(probs)[::-1]
    classes = [str(c) for c in model["classes"]]

    top_idx = int(order[0])
    second_idx = int(order[1]) if len(order) > 1 else top_idx
    top_label = classes[top_idx]
    top_prob = float(probs[top_idx])
    second_prob = float(probs[second_idx])
    gap = top_prob - second_prob

    centroid_sims = (xn @ model["centroids"].T)[0]
    min_dist = float(1.0 - centroid_sims.max())
    nearest_centroid_idx = int(np.argmax(centroid_sims))
    nearest_centroid_label = classes[nearest_centroid_idx]

    floor = float(cfg["uncertainty_floor_override"]) if cfg.get("uncertainty_floor_override") is not None else float(model["floor"])
    threshold = float(cfg["distance_threshold_override"]) if cfg.get("distance_threshold_override") is not None else float(model["threshold"])
    margin = float(cfg["margin_override"]) if cfg.get("margin_override") is not None else float(model["margin"])

    if top_prob < floor:
        raw_status = "unfamiliar_review"
    elif min_dist > threshold or gap < margin:
        raw_status = "ambiguous"
    elif top_label in NOISE_LABELS:
        raw_status = "noise"
    elif top_label == "empty":
        raw_status = "empty_frame"
    else:
        raw_status = "known"

    decision = DECISION_MAP[raw_status]
    # Novelty score: normalized combination of distance & (1 - top_prob), bounded [0, 1]
    novelty_score = float(np.clip(0.55 * min(min_dist / max(threshold, 1e-5), 1.5) / 1.5 + 0.45 * (1.0 - top_prob), 0.0, 1.0))

    alternatives = [
        {
            "label": classes[int(idx)],
            "model_score": round(float(probs[int(idx)]), 4),
            "centroid_distance": round(float(1.0 - centroid_sims[int(idx)]), 4),
        }
        for idx in order[: min(5, len(order))]
    ]

    return {
        "raw_status": raw_status,
        "decision": decision,
        "predicted_category": top_label,
        "candidate_species": top_label if raw_status in ("known", "ambiguous", "unfamiliar_review") else None,
        "model_score": round(top_prob, 4),
        "second_score": round(second_prob, 4),
        "top_two_gap": round(gap, 4),
        "distance_to_centroid": round(min_dist, 4),
        "nearest_centroid_label": nearest_centroid_label,
        "score_floor": round(floor, 4),
        "distance_threshold": round(threshold, 4),
        "margin_threshold": round(margin, 4),
        "novelty_score": round(novelty_score, 4),
        "alternatives": alternatives,
        "normalized_embedding": xn[0].tolist(),
    }


def assess_audio_quality(x: np.ndarray, sr: int = 16000) -> Dict[str, Any]:
    if len(x) == 0:
        return {"quality_score": 0.0, "rms": 0.0, "peak": 0.0, "snr_db": 0.0, "clipping_ratio": 0.0, "silence_ratio": 1.0, "warnings": ["Empty audio signal"]}

    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    clipping_ratio = float(np.mean(np.abs(x) >= 0.99))

    # Frame-level RMS for SNR & silence estimation
    frame_len = max(1, int(0.05 * sr))
    n_frames = max(1, len(x) // frame_len)
    frames = x[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-8
    noise_floor = float(np.percentile(frame_rms, 15))
    signal_peak = float(np.percentile(frame_rms, 95))
    snr_db = float(20.0 * np.log10(max(signal_peak, 1e-8) / max(noise_floor, 1e-8)))
    silence_ratio = float(np.mean(frame_rms < 1e-3))

    warnings = []
    if peak < 1e-4 or silence_ratio > 0.95:
        warnings.append("Near-silent recording; insufficient acoustic energy")
    if clipping_ratio > 0.01:
        warnings.append(f"Microphone clipping detected ({clipping_ratio * 100:.1f}% samples)")
    if snr_db < 6.0 and peak >= 1e-4:
        warnings.append(f"Low estimated SNR ({snr_db:.1f} dB); heavy background floor")

    snr_norm = float(np.clip(snr_db / 25.0, 0.0, 1.0))
    energy_norm = float(np.clip(rms / 0.05, 0.0, 1.0))
    clip_penalty = float(np.clip(clipping_ratio * 10.0, 0.0, 0.5))
    quality_score = float(np.clip(0.6 * snr_norm + 0.4 * energy_norm - clip_penalty, 0.0, 1.0))

    return {
        "quality_score": round(quality_score, 4),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "snr_db": round(snr_db, 2),
        "clipping_ratio": round(clipping_ratio, 4),
        "silence_ratio": round(silence_ratio, 4),
        "duration_seconds": round(len(x) / sr, 2),
        "warnings": warnings,
    }


def compute_audio_visuals(x: np.ndarray, sr: int = 16000) -> Dict[str, Any]:
    """Compute lightweight waveform envelope and Mel-spectrogram data for the Acoustic Lab."""
    # Downsample waveform to ~240 points for interactive envelope
    n_bins = 240
    if len(x) >= n_bins:
        chunk = len(x) // n_bins
        trimmed = x[: chunk * n_bins].reshape(n_bins, chunk)
        wf_min = trimmed.min(axis=1).tolist()
        wf_max = trimmed.max(axis=1).tolist()
    else:
        wf_min = x.tolist()
        wf_max = x.tolist()

    # Compute spectrogram (first 30 seconds max to keep payload fast)
    max_spec_samples = min(len(x), 30 * sr)
    seg = x[:max_spec_samples]
    if len(seg) < 512:
        seg = np.pad(seg, (0, 512 - len(seg)))
    freqs, times, Sxx = scipy_signal.spectrogram(seg, fs=sr, nperseg=512, noverlap=384)
    # Downsample frequency & time axes for JSON transport (64 freq bins x 120 time steps)
    Sxx_db = 10.0 * np.log10(Sxx + 1e-10)
    f_step = max(1, len(freqs) // 64)
    t_step = max(1, len(times) // 120)
    Sxx_sub = Sxx_db[::f_step, ::t_step]
    return {
        "waveform_min": [round(float(v), 4) for v in wf_min],
        "waveform_max": [round(float(v), 4) for v in wf_max],
        "spectrogram_db": [[round(float(v), 1) for v in row] for row in Sxx_sub],
        "spec_freqs_hz": [round(float(f), 1) for f in freqs[::f_step]],
        "spec_times_s": [round(float(t), 2) for t in times[::t_step]],
    }


def assess_image_quality(im: Image.Image) -> Dict[str, Any]:
    rgb = np.asarray(im.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean() / 255.0)
    contrast = float(gray.std() / 255.0)

    # Background dependency proxy: center vs border edge energy ratio
    h, w = gray.shape
    ch1, ch2 = int(h * 0.25), int(h * 0.75)
    cw1, cw2 = int(w * 0.25), int(w * 0.75)
    center_std = float(gray[ch1:ch2, cw1:cw2].std())
    border_std = float(gray.std()) + 1e-5
    center_focus_ratio = float(np.clip(center_std / border_std, 0.0, 2.0))

    warnings = []
    if lap_var < 60.0:
        warnings.append(f"Motion blur or out-of-focus frame (Laplacian variance {lap_var:.1f})")
    if brightness < 0.15:
        warnings.append(f"Very dark frame (mean brightness {brightness:.2f})")
    elif brightness > 0.90:
        warnings.append(f"Overexposed frame (mean brightness {brightness:.2f})")
    if contrast < 0.08:
        warnings.append("Low contrast / possible lens obstruction or fog")

    blur_norm = float(np.clip(lap_var / 250.0, 0.0, 1.0))
    bright_norm = float(1.0 - abs(brightness - 0.5) * 1.6)
    contrast_norm = float(np.clip(contrast / 0.25, 0.0, 1.0))
    quality_score = float(np.clip(0.45 * blur_norm + 0.30 * max(0.0, bright_norm) + 0.25 * contrast_norm, 0.0, 1.0))

    # Candidate foreground regions via OpenCV edge/saliency (explicitly labelled as heuristic proposal, not MegaDetector)
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)
    edges = cv2.Canny(blurred, 30, 100)
    dilated = cv2.dilate(edges, np.ones((15, 15), np.uint8), iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    proposals = []
    min_area = 0.02 * (h * w)
    max_area = 0.85 * (h * w)
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area:
            x, y, bw, bh = cv2.boundingRect(cnt)
            proposals.append({
                "x": round(x / w, 4),
                "y": round(y / h, 4),
                "w": round(bw / w, 4),
                "h": round(bh / h, 4),
                "area_ratio": round(area / (h * w), 4),
                "detector": "opencv_saliency_proposal",
            })

    return {
        "quality_score": round(quality_score, 4),
        "laplacian_variance": round(lap_var, 2),
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "center_focus_ratio": round(center_focus_ratio, 3),
        "width": w,
        "height": h,
        "candidate_regions": proposals,
        "warnings": warnings,
    }


def build_competing_hypotheses(
    score_res: Dict[str, Any],
    quality: Dict[str, Any],
    interference_matches: List[Dict[str, Any]],
    recurrence_count: int,
    stability_score: Optional[float],
    metadata: Dict[str, Any],
    segment_predictions: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate H1-H7 using only traceable, measured numerical features."""
    prob = score_res["model_score"]
    floor = score_res["score_floor"]
    dist = score_res["distance_to_centroid"]
    thresh = score_res["distance_threshold"]
    gap = score_res["top_two_gap"]
    q_score = quality.get("quality_score", 0.5)
    pred = score_res["predicted_category"]
    max_neg_sim = max((m["similarity"] for m in interference_matches), default=0.0)

    hypotheses = []

    # H1: Known species
    h1_sup, h1_opp = [], []
    if pred not in NOISE_LABELS and pred != "empty" and prob >= floor:
        h1_sup.append(f"Top score {prob:.3f} exceeds floor {floor:.3f} for '{pred}'")
    else:
        h1_opp.append(f"Top score {prob:.3f} below floor {floor:.3f} or non-species label '{pred}'")
    if dist <= thresh:
        h1_sup.append(f"Centroid distance {dist:.3f} within threshold {thresh:.3f}")
    else:
        h1_opp.append(f"Centroid distance {dist:.3f} exceeds threshold {thresh:.3f}")
    h1_score = float(np.clip(prob * (1.0 - min(dist, 1.0)) if pred not in NOISE_LABELS and pred != "empty" else 0.1, 0.0, 1.0))
    hypotheses.append({
        "code": "H1",
        "name": "Known species",
        "status": "supported" if score_res["decision"] == "KNOWN_SPECIES" else "weak" if h1_score > 0.35 else "contradicted",
        "score": round(h1_score, 4),
        "supporting_evidence": h1_sup,
        "opposing_evidence": h1_opp,
    })

    # H2: Environmental interference
    h2_sup, h2_opp = [], []
    if pred in NOISE_LABELS:
        h2_sup.append(f"Classifier predicts environmental noise class '{pred}' ({prob:.3f})")
    if max_neg_sim > 0.65:
        h2_sup.append(f"Matches verified interference memory (cosine sim {max_neg_sim:.3f})")
    else:
        h2_opp.append("No strong match to verified interference library")
    if q_score > 0.6 and pred not in NOISE_LABELS:
        h2_opp.append(f"Signal quality is {q_score:.2f} with non-noise top class")
    h2_score = float(np.clip(max(prob if pred in NOISE_LABELS else 0.0, max_neg_sim), 0.0, 1.0))
    hypotheses.append({
        "code": "H2",
        "name": "Environmental interference",
        "status": "supported" if score_res["decision"] == "ENVIRONMENTAL_NOISE" or max_neg_sim >= 0.8 else "plausible" if h2_score >= 0.45 else "weak",
        "score": round(h2_score, 4),
        "supporting_evidence": h2_sup,
        "opposing_evidence": h2_opp,
    })

    # H3: Distorted known species
    h3_sup, h3_opp = [], []
    if q_score < 0.45 and pred not in NOISE_LABELS:
        h3_sup.append(f"Degraded signal quality ({q_score:.2f}) may depress known-species score ({prob:.3f})")
    else:
        h3_opp.append(f"Signal quality ({q_score:.2f}) is adequate")
    if stability_score is not None and stability_score < 0.7:
        h3_sup.append(f"Prediction unstable under counterfactual transforms (stability {stability_score:.2f})")
    h3_score = float(np.clip((1.0 - q_score) * 0.6 + (1.0 - (stability_score or 0.8)) * 0.4, 0.0, 1.0))
    hypotheses.append({
        "code": "H3",
        "name": "Distorted known species",
        "status": "plausible" if h3_score >= 0.45 else "weak",
        "score": round(h3_score, 4),
        "supporting_evidence": h3_sup,
        "opposing_evidence": h3_opp,
    })

    # H4: Recording or camera artefact
    h4_sup, h4_opp = [], []
    warnings = quality.get("warnings", [])
    if warnings:
        h4_sup.extend(warnings)
    else:
        h4_opp.append("No clipping, extreme blur, or exposure warnings detected")
    h4_score = float(np.clip(len(warnings) * 0.35 + (1.0 - q_score) * 0.3, 0.0, 1.0))
    hypotheses.append({
        "code": "H4",
        "name": "Recording or camera artefact",
        "status": "plausible" if h4_score >= 0.5 else "weak",
        "score": round(h4_score, 4),
        "supporting_evidence": h4_sup,
        "opposing_evidence": h4_opp,
    })

    # H5: Potentially unfamiliar biological pattern
    h5_sup, h5_opp = [], []
    if score_res["decision"] == "UNFAMILIAR_BIOLOGICAL_CANDIDATE":
        h5_sup.append(f"Score {prob:.3f} < floor {floor:.3f}; novelty {score_res['novelty_score']:.3f}")
    if dist > thresh:
        h5_sup.append(f"Embedding distance {dist:.3f} > threshold {thresh:.3f}")
    if q_score >= 0.45:
        h5_sup.append(f"Clean signal quality ({q_score:.2f}) rules out pure artefact")
    else:
        h5_opp.append(f"Low signal quality ({q_score:.2f}) weakens novelty claim")
    if recurrence_count > 1:
        h5_sup.append(f"Matches {recurrence_count} independent observations in Discovery Memory")
    if max_neg_sim >= 0.78:
        h5_opp.append(f"High similarity ({max_neg_sim:.2f}) to known interference")
    h5_score = float(np.clip(score_res["novelty_score"] * 0.65 + q_score * 0.25 + min(recurrence_count - 1, 3) * 0.05 - max_neg_sim * 0.3, 0.0, 1.0))
    hypotheses.append({
        "code": "H5",
        "name": "Potentially unfamiliar biological pattern",
        "status": "supported" if score_res["decision"] == "UNFAMILIAR_BIOLOGICAL_CANDIDATE" and q_score >= 0.45 else "plausible" if h5_score >= 0.45 else "weak",
        "score": round(h5_score, 4),
        "supporting_evidence": h5_sup,
        "opposing_evidence": h5_opp,
    })

    # H6: Insufficient evidence
    h6_sup, h6_opp = [], []
    if q_score < 0.3:
        h6_sup.append(f"Very low signal quality ({q_score:.2f})")
    if not metadata.get("habitat") and metadata.get("latitude") is None:
        h6_sup.append("No ecological or geographic metadata provided")
    if gap < score_res["margin_threshold"]:
        h6_sup.append(f"Narrow top-two margin ({gap:.3f} < {score_res['margin_threshold']:.3f})")
    if q_score >= 0.5 and gap >= score_res["margin_threshold"]:
        h6_opp.append("Signal quality and class separation are sufficient for assessment")
    h6_score = float(np.clip((1.0 - q_score) * 0.6 + (0.3 if gap < score_res["margin_threshold"] else 0.0), 0.0, 1.0))
    hypotheses.append({
        "code": "H6",
        "name": "Insufficient evidence",
        "status": "supported" if q_score < 0.25 else "plausible" if h6_score >= 0.45 else "weak",
        "score": round(h6_score, 4),
        "supporting_evidence": h6_sup,
        "opposing_evidence": h6_opp,
    })

    # H7: Multiple simultaneous biological sources
    h7_sup, h7_opp = [], []
    distinct_bio = set()
    if segment_predictions:
        for s in segment_predictions:
            if s["predicted_category"] not in NOISE_LABELS and s["predicted_category"] != "empty":
                distinct_bio.add(s["predicted_category"])
    if len(distinct_bio) > 1:
        h7_sup.append(f"Multiple biological candidates across segments: {', '.join(sorted(distinct_bio))}")
    elif gap < score_res["margin_threshold"] and pred not in NOISE_LABELS:
        h7_sup.append(f"Competing top-two candidates ({score_res['alternatives'][0]['label']} vs {score_res['alternatives'][1]['label'] if len(score_res['alternatives'])>1 else 'N/A'})")
    else:
        h7_opp.append("Single dominant candidate across observation")
    h7_score = float(np.clip(0.35 * max(0, len(distinct_bio) - 1) + (0.4 if gap < score_res["margin_threshold"] else 0.0), 0.0, 1.0))
    hypotheses.append({
        "code": "H7",
        "name": "Multiple simultaneous biological sources",
        "status": "plausible" if h7_score >= 0.4 else "weak",
        "score": round(h7_score, 4),
        "supporting_evidence": h7_sup,
        "opposing_evidence": h7_opp,
    })

    return hypotheses


def compute_priority_heuristic(
    novelty_score: float,
    quality_score: float,
    predicted_category: str,
    recurrence_count: int,
    stability_score: Optional[float],
    metadata: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Configurable investigation priority heuristic (not a probability of discovering a new species)."""
    w = weights or DEFAULT_SETTINGS["priority_weights"]
    bio_evidence = 0.2 if predicted_category in NOISE_LABELS or predicted_category == "empty" else quality_score
    recurrence_norm = float(np.clip((recurrence_count - 1) / 4.0, 0.0, 1.0))
    context_items = sum(
        1 for k in ("station_id", "latitude", "longitude", "habitat", "timestamp") if metadata.get(k) is not None
    )
    context_norm = context_items / 5.0

    components = {
        "novelty": (novelty_score, w.get("novelty", 0.30)),
        "biological_evidence": (bio_evidence, w.get("biological_evidence", 0.25)),
        "independent_recurrence": (recurrence_norm, w.get("independent_recurrence", 0.20)),
        "contextual_support": (context_norm, w.get("contextual_support", 0.10)),
    }
    if stability_score is not None:
        components["prediction_stability"] = (stability_score, w.get("prediction_stability", 0.15))

    total_w = sum(cw for _, cw in components.values()) or 1.0
    score = sum(val * cw for val, cw in components.values()) / total_w

    return {
        "priority_score": round(float(np.clip(score, 0.0, 1.0)), 4),
        "disclaimer": "Investigation priority heuristic only — not a probability of discovering a new species.",
        "breakdown": {
            k: {"value": round(float(v), 4), "weight": round(float(cw / total_w), 4)}
            for k, (v, cw) in components.items()
        },
    }


def spectral_noise_reduce(x: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Simple, deterministic spectral-gating noise reduction for audio counterfactuals."""
    if len(x) < 512:
        return x
    f, t, Zxx = scipy_signal.stft(x, fs=sr, nperseg=512, noverlap=384)
    mag = np.abs(Zxx)
    noise_profile = np.percentile(mag, 20, axis=1, keepdims=True)
    mask = np.clip((mag - 1.5 * noise_profile) / (mag + 1e-8), 0.1, 1.0)
    _, cleaned = scipy_signal.istft(Zxx * mask, fs=sr, nperseg=512, noverlap=384)
    return cleaned[: len(x)].astype(np.float32)


def run_audio_challenge(
    file_path: Path,
    original_score: Dict[str, Any],
    settings: Dict[str, Any],
    interference_matches: List[Dict[str, Any]],
) -> Dict[str, Any]:
    x, sr = decode_audio(file_path, max_seconds=settings.get("max_audio_seconds", 300.0))
    model = REGISTRY.get_classifier("audio")
    variants = []

    # 1. Original
    variants.append({
        "variant_name": "Original recording",
        "description": "Unmodified 16kHz mono waveform",
        "decision": original_score["decision"],
        "predicted_category": original_score["predicted_category"],
        "model_score": original_score["model_score"],
        "distance_to_centroid": original_score["distance_to_centroid"],
        "matches_original": True,
        "notes": "Baseline prediction",
    })

    # 2. Noise-reduced
    cleaned = spectral_noise_reduce(x, sr)
    emb_clean = embed_audio_waveform(cleaned)
    sc_clean = score_embedding(model, emb_clean, settings)
    variants.append({
        "variant_name": "Noise-reduced recording",
        "description": "Spectral-gated background attenuation",
        "decision": sc_clean["decision"],
        "predicted_category": sc_clean["predicted_category"],
        "model_score": sc_clean["model_score"],
        "distance_to_centroid": sc_clean["distance_to_centroid"],
        "matches_original": sc_clean["decision"] == original_score["decision"] and sc_clean["predicted_category"] == original_score["predicted_category"],
        "notes": "Tests sensitivity to stationary background noise",
    })

    # 3. Highest-energy 5s segment
    win = int(settings.get("audio_window_seconds", 5.0) * sr)
    if len(x) > win:
        energies = [float(np.mean(x[i : i + win] ** 2)) for i in range(0, len(x) - win + 1, max(1, win // 2))]
        best_idx = int(np.argmax(energies)) * max(1, win // 2)
        seg = x[best_idx : best_idx + win]
        emb_seg = embed_audio_waveform(seg)
        sc_seg = score_embedding(model, emb_seg, settings)
        variants.append({
            "variant_name": "Peak-energy segment",
            "description": f"5s window starting at {best_idx / sr:.1f}s",
            "decision": sc_seg["decision"],
            "predicted_category": sc_seg["predicted_category"],
            "model_score": sc_seg["model_score"],
            "distance_to_centroid": sc_seg["distance_to_centroid"],
            "matches_original": sc_seg["decision"] == original_score["decision"] and sc_seg["predicted_category"] == original_score["predicted_category"],
            "notes": "Isolates strongest acoustic event",
        })

    # 4. Gain-normalized (+6dB / peak normalized)
    peak = np.max(np.abs(x)) + 1e-8
    norm_x = (x / peak * 0.7).astype(np.float32)
    emb_norm = embed_audio_waveform(norm_x)
    sc_norm = score_embedding(model, emb_norm, settings)
    variants.append({
        "variant_name": "Amplitude-normalized",
        "description": "Peak-normalized to -3 dBFS",
        "decision": sc_norm["decision"],
        "predicted_category": sc_norm["predicted_category"],
        "model_score": sc_norm["model_score"],
        "distance_to_centroid": sc_norm["distance_to_centroid"],
        "matches_original": sc_norm["decision"] == original_score["decision"] and sc_norm["predicted_category"] == original_score["predicted_category"],
        "notes": "Tests robustness to recording gain / distance",
    })

    matches = sum(1 for v in variants[1:] if v["matches_original"])
    stability = round(matches / max(1, len(variants) - 1), 4)
    if stability >= 0.67 and not interference_matches:
        verdict = "supported"
        explanation = f"Original prediction '{original_score['predicted_category']}' ({original_score['decision']}) remained consistent across {matches}/{len(variants)-1} acoustic counterfactuals."
    elif stability >= 0.34:
        verdict = "uncertain"
        explanation = f"Prediction shifted under {len(variants)-1-matches}/{len(variants)-1} transforms; treat as uncertain and inspect segment evidence."
    else:
        verdict = "requires_investigation"
        explanation = "Original prediction collapsed under counterfactual transforms; requires expert review."

    return {
        "stability_score": stability,
        "verdict": verdict,
        "explanation": explanation,
        "variants": variants,
        "interference_matches": interference_matches,
    }


def run_image_challenge(
    file_path: Path,
    original_score: Dict[str, Any],
    quality: Dict[str, Any],
    settings: Dict[str, Any],
    interference_matches: List[Dict[str, Any]],
) -> Dict[str, Any]:
    im = ImageOps.exif_transpose(Image.open(file_path)).convert("RGB")
    model = REGISTRY.get_classifier("image")
    variants = []

    variants.append({
        "variant_name": "Original image",
        "description": "Unmodified camera-trap frame",
        "decision": original_score["decision"],
        "predicted_category": original_score["predicted_category"],
        "model_score": original_score["model_score"],
        "distance_to_centroid": original_score["distance_to_centroid"],
        "matches_original": True,
        "notes": "Baseline prediction",
    })

    # 2. Candidate animal crop (center or saliency proposal)
    proposals = quality.get("candidate_regions", [])
    w, h = im.size
    if proposals:
        p = proposals[0]
        box = (int(p["x"] * w), int(p["y"] * h), int((p["x"] + p["w"]) * w), int((p["y"] + p["h"]) * h))
        crop_desc = "Salient foreground proposal crop"
    else:
        box = (int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8))
        crop_desc = "Center 60% subject crop"
    crop_im = im.crop(box)
    sc_crop = score_embedding(model, embed_image_pil(crop_im), settings)
    variants.append({
        "variant_name": "Subject crop",
        "description": crop_desc,
        "decision": sc_crop["decision"],
        "predicted_category": sc_crop["predicted_category"],
        "model_score": sc_crop["model_score"],
        "distance_to_centroid": sc_crop["distance_to_centroid"],
        "matches_original": sc_crop["decision"] == original_score["decision"] and sc_crop["predicted_category"] == original_score["predicted_category"],
        "notes": "Tests whether prediction depends on subject vs background",
    })

    # 3. Background-only mask (mask out center/proposal)
    bg_arr = np.asarray(im).copy()
    bg_arr[box[1] : box[3], box[0] : box[2]] = int(bg_arr.mean())
    bg_im = Image.fromarray(bg_arr)
    sc_bg = score_embedding(model, embed_image_pil(bg_im), settings)
    bg_leakage = sc_bg["predicted_category"] == original_score["predicted_category"] and sc_bg["model_score"] >= original_score["model_score"] * 0.9
    variants.append({
        "variant_name": "Background-only mask",
        "description": "Foreground masked with frame mean",
        "decision": sc_bg["decision"],
        "predicted_category": sc_bg["predicted_category"],
        "model_score": sc_bg["model_score"],
        "distance_to_centroid": sc_bg["distance_to_centroid"],
        "matches_original": not bg_leakage,
        "notes": "Warning: background alone drives same prediction!" if bg_leakage else "Prediction drops when subject is masked (healthy)",
    })

    # 4. Brightness-normalized (autocontrast)
    bright_im = ImageOps.autocontrast(im, cutoff=1)
    sc_bright = score_embedding(model, embed_image_pil(bright_im), settings)
    variants.append({
        "variant_name": "Brightness-normalized",
        "description": "Autocontrast exposure normalization",
        "decision": sc_bright["decision"],
        "predicted_category": sc_bright["predicted_category"],
        "model_score": sc_bright["model_score"],
        "distance_to_centroid": sc_bright["distance_to_centroid"],
        "matches_original": sc_bright["decision"] == original_score["decision"] and sc_bright["predicted_category"] == original_score["predicted_category"],
        "notes": "Tests sensitivity to night/shadow exposure",
    })

    matches = sum(1 for v in variants[1:] if v["matches_original"])
    stability = round(matches / max(1, len(variants) - 1), 4)
    if stability >= 0.67 and not bg_leakage:
        verdict = "supported"
        explanation = f"Visual prediction '{original_score['predicted_category']}' is supported across subject crop and exposure normalization without background leakage."
    elif bg_leakage:
        verdict = "requires_investigation"
        explanation = "Background-only counterfactual produced a similar high-confidence prediction, indicating potential habitat/background shortcut bias."
    else:
        verdict = "uncertain"
        explanation = "Visual prediction shifted under crop or lighting normalization; expert inspection recommended."

    return {
        "stability_score": stability,
        "verdict": verdict,
        "explanation": explanation,
        "variants": variants,
        "interference_matches": interference_matches,
    }


def compute_embedding_projection(
    embeddings: np.ndarray,
    method: str = "pca",
    eps: float = 0.45,
    min_samples: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cluster in original normalized feature space via DBSCAN, then project to 2D & 3D."""
    if len(embeddings) == 0:
        return np.empty((0, 2)), np.empty((0, 3)), np.array([])

    xn = normalize(embeddings)
    if len(xn) >= min_samples:
        cluster_labels = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit_predict(xn)
    else:
        cluster_labels = np.array([-1] * len(xn))

    n_samples, n_dims = xn.shape
    if n_samples < 3:
        coords_2d = np.pad(xn[:, :2], ((0, 0), (0, max(0, 2 - n_dims))))[:, :2]
        coords_3d = np.pad(xn[:, :3], ((0, 0), (0, max(0, 3 - n_dims))))[:, :3]
        return coords_2d, coords_3d, cluster_labels

    if method == "umap" and umap is not None and n_samples >= 10:
        try:
            coords_2d = umap.UMAP(n_components=2, n_neighbors=min(15, n_samples - 1), metric="cosine", random_state=42).fit_transform(xn)
            coords_3d = umap.UMAP(n_components=3, n_neighbors=min(15, n_samples - 1), metric="cosine", random_state=42).fit_transform(xn)
            return coords_2d, coords_3d, cluster_labels
        except Exception:
            pass

    n_comp_2 = min(2, n_samples, n_dims)
    p2 = PCA(n_components=n_comp_2, random_state=42).fit_transform(xn)
    if n_comp_2 < 2:
        p2 = np.pad(p2, ((0, 0), (0, 2 - n_comp_2)))

    n_comp_3 = min(3, n_samples, n_dims)
    p3 = PCA(n_components=n_comp_3, random_state=42).fit_transform(xn)
    if n_comp_3 < 3:
        p3 = np.pad(p3, ((0, 0), (0, 3 - n_comp_3)))

    return p2, p3, cluster_labels


def run_benchmark_evaluation(task: str, stress_test: Optional[str] = None, intensity: float = 0.25) -> Dict[str, Any]:
    """Evaluate existing classifier on cached *_features.npz with optional controlled stress perturbations."""
    feat_path = ROOT_DIR / f"{task}_features.npz"
    if not feat_path.exists():
        raise FileNotFoundError(f"Feature file not found: {feat_path}")

    q = np.load(feat_path)
    X = q["X"].astype(float)
    meta = q["meta"]
    y, s, _ = meta[:, 1:4].T
    test_mask = s == "test"
    unk_mask = s == "unknown"
    ev_mask = test_mask | unk_mask

    model = REGISTRY.get_classifier(task)

    def eval_matrix(X_mat: np.ndarray) -> Dict[str, Any]:
        X_ev = X_mat[ev_mask]
        y_ev = y[ev_mask]
        is_unk = unk_mask[ev_mask]

        x_norm = normalize((X_ev - model["center"]) / model["scale"])
        z = x_norm @ model["W"].T + model["b"]
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        preds = model["classes"][p.argmax(1)]
        max_p = p.max(1)
        dist = 1.0 - (x_norm @ model["centroids"].T).max(1)

        known_y = y_ev[~is_unk]
        known_pred = preds[~is_unk]
        labels_sorted = sorted(set(known_y.tolist()))
        cm = confusion_matrix(known_y, known_pred, labels=labels_sorted).tolist()

        floor = float(model["floor"])
        thresh = float(model["threshold"])
        unk_flagged_conf = int(np.sum(max_p[is_unk] < floor))
        known_flagged_conf = int(np.sum(max_p[~is_unk] < floor))

        return {
            "closed_macro_f1": round(float(f1_score(known_y, known_pred, average="macro")), 4),
            "closed_accuracy": round(float(accuracy_score(known_y, known_pred)), 4),
            "closed_precision": round(float(precision_score(known_y, known_pred, average="macro", zero_division=0)), 4),
            "closed_recall": round(float(recall_score(known_y, known_pred, average="macro", zero_division=0)), 4),
            "confidence_auroc": round(float(roc_auc_score(is_unk, 1.0 - max_p)), 4),
            "distance_auroc": round(float(roc_auc_score(is_unk, dist)), 4),
            "unknown_recall_confidence": round(float(unk_flagged_conf / max(1, int(is_unk.sum()))), 4),
            "false_positive_rate_confidence": round(float(known_flagged_conf / max(1, int((~is_unk).sum()))), 4),
            "unknown_recall_distance": round(float(np.sum(dist[is_unk] > thresh) / max(1, int(is_unk.sum()))), 4),
            "confusion_matrix": {"labels": labels_sorted, "matrix": cm},
            "test_known_count": int((~is_unk).sum()),
            "test_unknown_count": int(is_unk.sum()),
        }

    baseline = eval_matrix(X)
    stressed = None
    if stress_test and stress_test != "none":
        rng = np.random.default_rng(42)
        X_pert = X.copy()
        if stress_test in ("noise", "blur", "brightness"):
            std = X.std(axis=0, keepdims=True) + 1e-6
            X_pert = X + rng.normal(0.0, intensity * std, size=X.shape)
        elif stress_test == "volume":
            X_pert = X * max(0.1, 1.0 - intensity)
        elif stress_test in ("missing_meta", "drop_modality"):
            # Zero out a fraction of feature dimensions to simulate degraded/missing signal
            drop_mask = rng.random(X.shape) > (intensity * 0.6)
            X_pert = X * drop_mask
        elif stress_test == "contradictory":
            # Blend 30% of test embeddings with a random other class centroid
            noise_idx = rng.integers(0, len(X), size=len(X))
            X_pert = (1.0 - intensity * 0.5) * X + (intensity * 0.5) * X[noise_idx]
        stressed = eval_matrix(X_pert)

    # Load existing starter-kit metrics JSON for reference
    metrics_json_path = ROOT_DIR / f"{task}_metrics.json"
    saved_metrics = json.loads(metrics_json_path.read_text()) if metrics_json_path.exists() else {}

    return {
        "task": task,
        "saved_metrics": saved_metrics,
        "baseline": baseline,
        "stress_test": stress_test or "none",
        "intensity": intensity,
        "stressed": stressed,
    }
