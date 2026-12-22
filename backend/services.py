import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.preprocessing import normalize
from sqlalchemy.orm import Session

from backend.config import DEFAULT_SETTINGS, NOISE_LABELS, ROOT_DIR
from backend.database import (
    AppSetting,
    InvestigationCase,
    MultimodalLink,
    NegativeEvidence,
    Observation,
    SpeciesReference,
)
from backend.ml_engine import (
    REGISTRY,
    assess_audio_quality,
    assess_image_quality,
    build_competing_hypotheses,
    compute_audio_visuals,
    compute_embedding_projection,
    compute_priority_heuristic,
    decode_audio,
    embed_audio_waveform,
    embed_image_pil,
    run_audio_challenge,
    run_image_challenge,
    score_embedding,
    sha256_file,
)
from PIL import Image, ImageOps


SPECIES_METADATA_CATALOG = {
    "dog": {"scientific_name": "Canis lupus familiaris", "taxonomy": "Mammalia > Carnivora > Canidae", "habitat": "Peri-urban / Forest edge"},
    "rooster": {"scientific_name": "Gallus gallus domesticus", "taxonomy": "Aves > Galliformes > Phasianidae", "habitat": "Rural / Agricultural edge"},
    "frog": {"scientific_name": "Anura spp.", "taxonomy": "Amphibia > Anura", "habitat": "Wetland / Riparian"},
    "cow": {"scientific_name": "Bos taurus", "taxonomy": "Mammalia > Artiodactyla > Bovidae", "habitat": "Pasture / Clearing"},
    "bobcat": {"scientific_name": "Lynx rufus", "taxonomy": "Mammalia > Carnivora > Felidae", "habitat": "Chaparral / Woodland"},
    "coyote": {"scientific_name": "Canis latrans", "taxonomy": "Mammalia > Carnivora > Canidae", "habitat": "Scrub / Grassland / Woodland"},
    "raccoon": {"scientific_name": "Procyon lotor", "taxonomy": "Mammalia > Carnivora > Procyonidae", "habitat": "Riparian / Mixed forest"},
    "empty": {"scientific_name": None, "taxonomy": "Non-biological / Empty frame", "habitat": "Camera-trap background"},
    "wind": {"scientific_name": None, "taxonomy": "Abiotic environmental interference", "habitat": "Open / Canopy"},
    "rain": {"scientific_name": None, "taxonomy": "Abiotic environmental interference", "habitat": "All habitats"},
    "thunderstorm": {"scientific_name": None, "taxonomy": "Abiotic environmental interference", "habitat": "Atmospheric"},
    "engine": {"scientific_name": None, "taxonomy": "Anthropogenic mechanical interference", "habitat": "Road / Trail"},
}


def get_settings_dict(db: Session) -> Dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULT_SETTINGS))
    for row in db.query(AppSetting).all():
        try:
            cfg[row.key] = json.loads(row.value_json)
        except Exception:
            pass
    return cfg


def update_settings_dict(db: Session, updates: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in updates.items():
        if k not in DEFAULT_SETTINGS:
            continue
        row = db.query(AppSetting).filter(AppSetting.key == k).first()
        val_json = json.dumps(v)
        if row:
            row.value_json = val_json
        else:
            db.add(AppSetting(key=k, value_json=val_json))
    db.commit()
    return get_settings_dict(db)


def seed_initial_data(db: Session):
    """Populate SpeciesReference from existing trained NPZ models if empty."""
    if db.query(SpeciesReference).count() == 0:
        for task in ("audio", "image", "frog"):
            try:
                model = REGISTRY.get_classifier(task)
            except FileNotFoundError:
                continue
            classes = [str(c) for c in model["classes"]]
            centroids = model["centroids"]
            for idx, cls_name in enumerate(classes):
                if db.query(SpeciesReference).filter(SpeciesReference.name == cls_name).first():
                    continue
                cat = SPECIES_METADATA_CATALOG.get(cls_name, {})
                is_interf = cls_name in NOISE_LABELS or cls_name == "empty"
                db.add(
                    SpeciesReference(
                        name=cls_name,
                        scientific_name=cat.get("scientific_name"),
                        taxonomy=cat.get("taxonomy"),
                        modality=task if task != "frog" else "tabular",
                        habitat=cat.get("habitat"),
                        description=f"Baseline reference class from {task}_model.npz",
                        verified_count=12 if task == "image" else 24,
                        model_supported=True,
                        is_interference=is_interf,
                        centroid_json=json.dumps(centroids[idx].tolist()),
                        source_attribution="Starter kit trained classifier",
                    )
                )
        db.commit()


def next_observation_code(db: Session) -> str:
    count = db.query(Observation).count() + 1
    return f"OBS-{count:05d}"


def next_case_code(db: Session) -> str:
    count = db.query(InvestigationCase).count() + 1
    return f"ECH-U-{count:04d}"


def find_negative_evidence_matches(
    db: Session, embedding: List[float], modality: str, threshold: float = 0.72
) -> List[Dict[str, Any]]:
    items = db.query(NegativeEvidence).filter(NegativeEvidence.modality == modality).all()
    if not items:
        return []
    emb = np.asarray(embedding, dtype=float)
    emb_norm = np.linalg.norm(emb) + 1e-8
    matches = []
    for item in items:
        ref = np.asarray(json.loads(item.embedding_json), dtype=float)
        if ref.shape != emb.shape:
            continue
        sim = float(np.dot(emb, ref) / (emb_norm * (np.linalg.norm(ref) + 1e-8)))
        if sim >= threshold:
            matches.append({
                "id": item.id,
                "label": item.label,
                "category": item.category,
                "similarity": round(sim, 4),
                "notes": item.notes,
            })
    matches.sort(key=lambda x: x["similarity"], reverse=True)
    return matches[:5]


def find_similar_discovery_cases(
    db: Session, embedding: List[float], modality: str, threshold: float = 0.78
) -> Tuple[Optional[InvestigationCase], float]:
    cases = (
        db.query(InvestigationCase)
        .filter(
            InvestigationCase.modality == modality,
            InvestigationCase.status.in_(["open", "in_review"]),
            InvestigationCase.representative_embedding_json.isnot(None),
        )
        .all()
    )
    if not cases:
        return None, 0.0
    emb = np.asarray(embedding, dtype=float)
    emb_norm = np.linalg.norm(emb) + 1e-8
    best_case = None
    best_sim = 0.0
    for c in cases:
        ref = np.asarray(json.loads(c.representative_embedding_json), dtype=float)
        if ref.shape != emb.shape:
            continue
        sim = float(np.dot(emb, ref) / (emb_norm * (np.linalg.norm(ref) + 1e-8)))
        if sim > best_sim:
            best_sim = sim
            best_case = c
    if best_case and best_sim >= threshold:
        return best_case, best_sim
    return None, best_sim


def _recommended_action(decision: str, quality_score: float, interference_matches: List[Dict[str, Any]]) -> str:
    if decision == "KNOWN_SPECIES":
        return "Log verified known-species detection; no escalation needed."
    if decision == "ENVIRONMENTAL_NOISE":
        return "Archive as environmental interference; verify only if biological call is suspected beneath noise."
    if decision == "EMPTY_FRAME":
        return "Archive empty camera-trap frame."
    if interference_matches:
        return f"Compare against verified interference '{interference_matches[0]['label']}' before escalating."
    if quality_score < 0.35:
        return "Flagged for quality review — low signal quality may explain uncertainty."
    if decision == "UNFAMILIAR_BIOLOGICAL_CANDIDATE":
        return "Escalate to Investigation Case; run Challenge Prediction and check Discovery Memory."
    return "Queue for expert review and counterfactual Challenge Prediction."


def analyze_and_store_audio(
    db: Session,
    file_path: Path,
    original_filename: str,
    metadata: Dict[str, Any],
) -> Observation:
    cfg = get_settings_dict(db)
    file_hash = sha256_file(file_path)
    dup = db.query(Observation).filter(Observation.file_hash == file_hash).first()

    x, sr = decode_audio(file_path, max_seconds=cfg.get("max_audio_seconds", 300.0))
    if len(x) == 0:
        raise ValueError("Decoded audio is empty")

    quality = assess_audio_quality(x, sr)
    visuals = compute_audio_visuals(x, sr)
    model = REGISTRY.get_classifier("audio")

    win_sec = float(cfg.get("audio_window_seconds", 5.0))
    overlap_sec = float(cfg.get("audio_overlap_seconds", 0.0))
    win_samples = max(16000, int(win_sec * sr))
    step_samples = max(8000, int((win_sec - overlap_sec) * sr))

    segments = []
    seg_embeddings = []
    for start in range(0, len(x), step_samples):
        seg = x[start : start + win_samples]
        if len(seg) < 8000 and start > 0:
            break
        emb = embed_audio_waveform(seg)
        sc = score_embedding(model, emb, cfg)
        if len(seg) < 16000 or np.max(np.abs(seg)) < 1e-4:
            sc["decision"] = "AMBIGUOUS_OBSERVATION"
        segments.append({
            "start_s": round(start / sr, 2),
            "end_s": round((start + len(seg)) / sr, 2),
            "decision": sc["decision"],
            "predicted_category": sc["predicted_category"],
            "model_score": sc["model_score"],
            "distance_to_centroid": sc["distance_to_centroid"],
            "novelty_score": sc["novelty_score"],
        })
        seg_embeddings.append(emb)
        if start + win_samples >= len(x):
            break

    # Aggregate clip-level embedding (mean of segment embeddings) & score
    mean_emb = np.mean(seg_embeddings, axis=0)
    clip_score = score_embedding(model, mean_emb, cfg)
    if np.max(np.abs(x)) < 1e-4:
        clip_score["decision"] = "AMBIGUOUS_OBSERVATION"

    neg_matches = find_negative_evidence_matches(
        db, clip_score["normalized_embedding"], "audio", cfg.get("negative_evidence_threshold", 0.80)
    )

    # Check Discovery Memory for similar unfamiliar cases (skipping duplicate count if same file_hash)
    matched_case = None
    recurrence = 1
    if clip_score["decision"] in ("UNFAMILIAR_BIOLOGICAL_CANDIDATE", "AMBIGUOUS_OBSERVATION"):
        matched_case, _ = find_similar_discovery_cases(
            db, clip_score["normalized_embedding"], "audio", cfg.get("similarity_threshold", 0.78)
        )
        if matched_case and not dup:
            recurrence = matched_case.occurrence_count + 1
        elif matched_case:
            recurrence = matched_case.occurrence_count

    hypotheses = build_competing_hypotheses(
        clip_score, quality, neg_matches, recurrence, None, metadata, segments
    )
    priority = compute_priority_heuristic(
        clip_score["novelty_score"],
        quality["quality_score"],
        clip_score["predicted_category"],
        recurrence,
        None,
        metadata,
        cfg.get("priority_weights"),
    )

    obs = Observation(
        observation_code=next_observation_code(db),
        modality="audio",
        source_file=original_filename,
        stored_path=str(file_path),
        file_hash=file_hash,
        station_id=metadata.get("station_id"),
        latitude=metadata.get("latitude"),
        longitude=metadata.get("longitude"),
        timestamp=metadata.get("timestamp") or datetime.now(timezone.utc).isoformat(),
        habitat=metadata.get("habitat"),
        temperature=metadata.get("temperature"),
        humidity=metadata.get("humidity"),
        device=metadata.get("device"),
        notes=metadata.get("notes"),
        decision=clip_score["decision"],
        predicted_category=clip_score["predicted_category"],
        candidate_species=clip_score["candidate_species"],
        model_score=clip_score["model_score"],
        calibrated_confidence=None,  # Explicitly distinct: logistic scores are not calibrated probabilities
        novelty_score=clip_score["novelty_score"],
        distance_to_centroid=clip_score["distance_to_centroid"],
        score_floor=clip_score["score_floor"],
        distance_threshold=clip_score["distance_threshold"],
        signal_quality=quality["quality_score"],
        recommended_action=_recommended_action(clip_score["decision"], quality["quality_score"], neg_matches),
        embedding_json=json.dumps(clip_score["normalized_embedding"]),
        segments_json=json.dumps({"segments": segments, "visuals": visuals}),
        evidence_json=json.dumps({
            "alternatives": clip_score["alternatives"],
            "interference_matches": neg_matches,
            "top_two_gap": clip_score["top_two_gap"],
            "nearest_centroid_label": clip_score["nearest_centroid_label"],
        }),
        hypotheses_json=json.dumps(hypotheses),
        quality_details_json=json.dumps(quality),
        priority_score=priority["priority_score"],
        priority_breakdown_json=json.dumps(priority),
        is_duplicate=dup is not None,
        duplicate_of_id=dup.id if dup else None,
        model_version=cfg.get("model_version", "echotrace-v1.0-baseline"),
    )
    db.add(obs)
    db.flush()

    if clip_score["decision"] in ("UNFAMILIAR_BIOLOGICAL_CANDIDATE", "AMBIGUOUS_OBSERVATION") and not dup:
        case = _attach_or_create_case(db, obs, matched_case, clip_score, hypotheses, priority)
        obs.investigation_id = case.id

    db.commit()
    db.refresh(obs)
    return obs


def analyze_and_store_image(
    db: Session,
    file_path: Path,
    original_filename: str,
    metadata: Dict[str, Any],
) -> Observation:
    cfg = get_settings_dict(db)
    file_hash = sha256_file(file_path)
    dup = db.query(Observation).filter(Observation.file_hash == file_hash).first()

    im = ImageOps.exif_transpose(Image.open(file_path)).convert("RGB")
    quality = assess_image_quality(im)
    model = REGISTRY.get_classifier("image")
    emb = embed_image_pil(im)
    img_score = score_embedding(model, emb, cfg)

    neg_matches = find_negative_evidence_matches(
        db, img_score["normalized_embedding"], "image", cfg.get("negative_evidence_threshold", 0.80)
    )

    matched_case = None
    recurrence = 1
    if img_score["decision"] in ("UNFAMILIAR_BIOLOGICAL_CANDIDATE", "AMBIGUOUS_OBSERVATION"):
        matched_case, _ = find_similar_discovery_cases(
            db, img_score["normalized_embedding"], "image", cfg.get("similarity_threshold", 0.78)
        )
        if matched_case and not dup:
            recurrence = matched_case.occurrence_count + 1
        elif matched_case:
            recurrence = matched_case.occurrence_count

    hypotheses = build_competing_hypotheses(
        img_score, quality, neg_matches, recurrence, None, metadata
    )
    priority = compute_priority_heuristic(
        img_score["novelty_score"],
        quality["quality_score"],
        img_score["predicted_category"],
        recurrence,
        None,
        metadata,
        cfg.get("priority_weights"),
    )

    obs = Observation(
        observation_code=next_observation_code(db),
        modality="image",
        source_file=original_filename,
        stored_path=str(file_path),
        file_hash=file_hash,
        station_id=metadata.get("station_id"),
        latitude=metadata.get("latitude"),
        longitude=metadata.get("longitude"),
        timestamp=metadata.get("timestamp") or datetime.now(timezone.utc).isoformat(),
        habitat=metadata.get("habitat"),
        temperature=metadata.get("temperature"),
        humidity=metadata.get("humidity"),
        device=metadata.get("device"),
        notes=metadata.get("notes"),
        decision=img_score["decision"],
        predicted_category=img_score["predicted_category"],
        candidate_species=img_score["candidate_species"],
        model_score=img_score["model_score"],
        calibrated_confidence=None,
        novelty_score=img_score["novelty_score"],
        distance_to_centroid=img_score["distance_to_centroid"],
        score_floor=img_score["score_floor"],
        distance_threshold=img_score["distance_threshold"],
        signal_quality=quality["quality_score"],
        recommended_action=_recommended_action(img_score["decision"], quality["quality_score"], neg_matches),
        embedding_json=json.dumps(img_score["normalized_embedding"]),
        evidence_json=json.dumps({
            "alternatives": img_score["alternatives"],
            "interference_matches": neg_matches,
            "top_two_gap": img_score["top_two_gap"],
            "nearest_centroid_label": img_score["nearest_centroid_label"],
        }),
        hypotheses_json=json.dumps(hypotheses),
        quality_details_json=json.dumps(quality),
        detections_json=json.dumps(quality.get("candidate_regions", [])),
        priority_score=priority["priority_score"],
        priority_breakdown_json=json.dumps(priority),
        is_duplicate=dup is not None,
        duplicate_of_id=dup.id if dup else None,
        model_version=cfg.get("model_version", "echotrace-v1.0-baseline"),
    )
    db.add(obs)
    db.flush()

    if img_score["decision"] in ("UNFAMILIAR_BIOLOGICAL_CANDIDATE", "AMBIGUOUS_OBSERVATION") and not dup:
        case = _attach_or_create_case(db, obs, matched_case, img_score, hypotheses, priority)
        obs.investigation_id = case.id

    db.commit()
    db.refresh(obs)
    return obs


def _attach_or_create_case(
    db: Session,
    obs: Observation,
    matched_case: Optional[InvestigationCase],
    score_res: Dict[str, Any],
    hypotheses: List[Dict[str, Any]],
    priority: Dict[str, Any],
) -> InvestigationCase:
    now = datetime.now(timezone.utc)
    if matched_case is not None:
        matched_case.occurrence_count += 1
        matched_case.latest_detected = now
        stations = json.loads(matched_case.stations_json or "[]")
        if obs.station_id and obs.station_id not in stations:
            stations.append(obs.station_id)
        matched_case.stations_json = json.dumps(stations)
        matched_case.priority_score = max(matched_case.priority_score or 0.0, priority["priority_score"])
        matched_case.priority_breakdown_json = json.dumps(priority)
        matched_case.competing_hypotheses_json = json.dumps(hypotheses)
        return matched_case

    stations = [obs.station_id] if obs.station_id else []
    case = InvestigationCase(
        case_code=next_case_code(db),
        modality=obs.modality,
        title=f"Unfamiliar {obs.modality} pattern near '{score_res['predicted_category']}'",
        status="open",
        priority_score=priority["priority_score"],
        priority_breakdown_json=json.dumps(priority),
        first_detected=now,
        latest_detected=now,
        occurrence_count=1,
        stations_json=json.dumps(stations),
        nearest_reference=score_res["predicted_category"],
        novelty_evidence_json=json.dumps({
            "novelty_score": score_res["novelty_score"],
            "distance_to_centroid": score_res["distance_to_centroid"],
            "model_score": score_res["model_score"],
        }),
        competing_hypotheses_json=json.dumps(hypotheses),
        recommended_action=obs.recommended_action,
        representative_embedding_json=obs.embedding_json,
    )
    db.add(case)
    db.flush()
    return case


def run_challenge_for_observation(db: Session, obs: Observation) -> Dict[str, Any]:
    cfg = get_settings_dict(db)
    if not obs.stored_path or not Path(obs.stored_path).exists():
        raise FileNotFoundError("Original media file is no longer available on disk for counterfactual challenge.")

    ev = json.loads(obs.evidence_json or "{}")
    neg_matches = ev.get("interference_matches", [])
    orig_score = {
        "decision": obs.decision,
        "predicted_category": obs.predicted_category or "unknown",
        "model_score": obs.model_score or 0.0,
        "distance_to_centroid": obs.distance_to_centroid or 1.0,
    }

    if obs.modality == "audio":
        res = run_audio_challenge(Path(obs.stored_path), orig_score, cfg, neg_matches)
    elif obs.modality == "image":
        quality = json.loads(obs.quality_details_json or "{}")
        res = run_image_challenge(Path(obs.stored_path), orig_score, quality, cfg, neg_matches)
    else:
        raise ValueError(f"Challenge Prediction is supported for audio and image observations, not '{obs.modality}'.")

    obs.challenge_json = json.dumps(res)
    # Recompute priority with stability_score
    meta = {
        "station_id": obs.station_id,
        "latitude": obs.latitude,
        "longitude": obs.longitude,
        "habitat": obs.habitat,
        "timestamp": obs.timestamp,
    }
    prio = compute_priority_heuristic(
        obs.novelty_score or 0.0,
        obs.signal_quality or 0.5,
        obs.predicted_category or "",
        1,
        res["stability_score"],
        meta,
        cfg.get("priority_weights"),
    )
    obs.priority_score = prio["priority_score"]
    obs.priority_breakdown_json = json.dumps(prio)
    db.commit()

    return {
        "observation_id": obs.id,
        "modality": obs.modality,
        "original_decision": obs.decision,
        "original_category": obs.predicted_category or "unknown",
        "original_score": obs.model_score or 0.0,
        **res,
    }


def late_fusion_multimodal(db: Session, obs_ids: List[int], notes: Optional[str] = None) -> Dict[str, Any]:
    """Combine compatible observations without averaging unrelated embedding spaces."""
    observations = db.query(Observation).filter(Observation.id.in_(obs_ids)).all()
    if len(observations) < 2:
        raise ValueError("Select at least two observations to perform multimodal evidence fusion.")

    modalities = {o.modality for o in observations}
    stations = {o.station_id for o in observations if o.station_id}
    compatibility_warnings = []
    if len(stations) > 1:
        compatibility_warnings.append(f"Observations originate from different stations ({', '.join(sorted(stations))}); treat fusion cautiously.")

    # Check geographic proximity if coordinates exist
    coords = [(o.latitude, o.longitude) for o in observations if o.latitude is not None and o.longitude is not None]
    if len(coords) >= 2:
        lat_diff = max(c[0] for c in coords) - min(c[0] for c in coords)
        lon_diff = max(c[1] for c in coords) - min(c[1] for c in coords)
        if lat_diff > 0.05 or lon_diff > 0.05:
            compatibility_warnings.append("Geographic coordinates differ by > ~5 km; observations may not represent the same event.")

    # Quality-weighted candidate aggregation
    candidate_weights: Dict[str, float] = {}
    modality_summaries = []
    unfamiliar_votes = 0
    for o in observations:
        q = max(0.1, float(o.signal_quality or 0.5))
        s = float(o.model_score or 0.0)
        cat = o.predicted_category or "unknown"
        if o.decision == "UNFAMILIAR_BIOLOGICAL_CANDIDATE":
            unfamiliar_votes += 1
        elif cat not in NOISE_LABELS and cat != "empty":
            candidate_weights[cat] = candidate_weights.get(cat, 0.0) + q * s
        modality_summaries.append({
            "observation_id": o.id,
            "observation_code": o.observation_code,
            "modality": o.modality,
            "decision": o.decision,
            "predicted_category": cat,
            "model_score": o.model_score,
            "signal_quality": o.signal_quality,
        })

    distinct_bio = list(candidate_weights.keys())
    if len(distinct_bio) > 1:
        combined_decision = "AMBIGUOUS_OBSERVATION"
        explanation = (
            f"Conflicting biological candidates preserved across modalities ({', '.join(distinct_bio)}). "
            "Multiple animals may be present or modalities captured different individuals."
        )
    elif unfamiliar_votes > 0 and not distinct_bio:
        combined_decision = "UNFAMILIAR_BIOLOGICAL_CANDIDATE"
        explanation = "No known species consensus; unfamiliar biological evidence present."
    elif len(distinct_bio) == 1 and unfamiliar_votes == 0:
        combined_decision = "KNOWN_SPECIES"
        explanation = f"Compatible evidence supports '{distinct_bio[0]}' across available modalities."
    elif len(distinct_bio) == 1 and unfamiliar_votes > 0:
        combined_decision = "AMBIGUOUS_OBSERVATION"
        explanation = f"One modality suggests '{distinct_bio[0]}' while another flags an unfamiliar pattern; preserving conflict."
    else:
        combined_decision = "ENVIRONMENTAL_NOISE"
        explanation = "Available modalities indicate environmental interference or empty frames."

    link = MultimodalLink(
        observation_ids_json=json.dumps(obs_ids),
        combined_decision=combined_decision,
        explanation_json=json.dumps({
            "explanation": explanation,
            "warnings": compatibility_warnings,
            "candidate_weights": candidate_weights,
            "modalities": modality_summaries,
            "notes": notes,
        }),
    )
    db.add(link)
    db.commit()
    db.refresh(link)

    return {
        "link_id": link.id,
        "observation_ids": obs_ids,
        "modalities_present": sorted(modalities),
        "combined_decision": combined_decision,
        "explanation": explanation,
        "compatibility_warnings": compatibility_warnings,
        "candidate_weights": {k: round(v, 4) for k, v in candidate_weights.items()},
        "modality_summaries": modality_summaries,
    }


def get_clusters_payload(db: Session, modality: str = "audio", method: str = "pca") -> Dict[str, Any]:
    """Combine baseline cached features (for reference context) + live DB observations in separate modality space."""
    cfg = get_settings_dict(db)
    eps = float(cfg.get("clustering_eps", 0.45))
    min_samples = int(cfg.get("clustering_min_samples", 2))

    points_meta = []
    embeddings = []

    # 1. Load baseline cached features for reference context
    feat_path = ROOT_DIR / f"{modality}_features.npz"
    if feat_path.exists():
        q = np.load(feat_path)
        X = q["X"].astype(float)
        meta = q["meta"]
        model = REGISTRY.get_classifier(modality)
        x_norm = normalize((X - model["center"]) / model["scale"])
        for i in range(len(X)):
            split = str(meta[i, 2])
            if split not in ("test", "unknown", "val"):
                continue
            label = str(meta[i, 1])
            kind = "unfamiliar" if split == "unknown" else ("interference" if label in NOISE_LABELS or label == "empty" else "known")
            embeddings.append(x_norm[i])
            points_meta.append({
                "id": f"ref-{modality}-{i}",
                "source": str(meta[i, 0]),
                "label": label,
                "split": split,
                "kind": kind,
                "is_live": False,
            })

    # 2. Load live DB observations for this modality
    live_obs = db.query(Observation).filter(Observation.modality == modality, Observation.embedding_json.isnot(None)).all()
    for o in live_obs:
        emb = np.asarray(json.loads(o.embedding_json), dtype=float)
        if embeddings and emb.shape != embeddings[0].shape:
            continue
        kind = (
            "unfamiliar"
            if o.decision == "UNFAMILIAR_BIOLOGICAL_CANDIDATE"
            else "interference"
            if o.decision in ("ENVIRONMENTAL_NOISE", "EMPTY_FRAME")
            else "ambiguous"
            if o.decision == "AMBIGUOUS_OBSERVATION"
            else "known"
        )
        embeddings.append(emb)
        points_meta.append({
            "id": f"obs-{o.id}",
            "observation_id": o.id,
            "observation_code": o.observation_code,
            "source": o.source_file or o.observation_code,
            "label": o.verified_label or o.predicted_category or o.decision,
            "split": "live",
            "kind": kind,
            "decision": o.decision,
            "novelty_score": o.novelty_score,
            "model_score": o.model_score,
            "is_live": True,
        })

    if not embeddings:
        return {"modality": modality, "method": method, "points": [], "clusters": []}

    emb_mat = np.vstack(embeddings)
    c2d, c3d, cluster_labels = compute_embedding_projection(emb_mat, method=method, eps=eps, min_samples=min_samples)

    points = []
    cluster_counts: Dict[int, int] = {}
    for idx, pm in enumerate(points_meta):
        cl = int(cluster_labels[idx])
        cluster_counts[cl] = cluster_counts.get(cl, 0) + 1
        points.append({
            **pm,
            "cluster": cl,
            "x": round(float(c2d[idx, 0]), 4),
            "y": round(float(c2d[idx, 1]), 4),
            "z": round(float(c3d[idx, 2]), 4),
        })

    clusters_summary = [
        {"cluster_id": cid, "count": cnt, "label": "Unassigned / Outlier" if cid == -1 else f"Cluster {cid}"}
        for cid, cnt in sorted(cluster_counts.items())
    ]
    return {
        "modality": modality,
        "method": method,
        "eps": eps,
        "min_samples": min_samples,
        "total_points": len(points),
        "points": points,
        "clusters": clusters_summary,
    }
