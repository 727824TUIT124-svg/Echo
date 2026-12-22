import csv
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.config import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, ROOT_DIR, TABULAR_EXTENSIONS, UPLOAD_DIR
from backend.database import (
    BenchmarkRun,
    InvestigationCase,
    NegativeEvidence,
    Observation,
    SpeciesReference,
    get_db,
    init_db,
)
from backend.ml_engine import (
    REGISTRY,
    build_competing_hypotheses,
    compute_priority_heuristic,
    run_benchmark_evaluation,
    score_embedding,
)
from backend.schemas import (
    BenchmarkRequest,
    ChallengeRequest,
    MultimodalAnalyzeRequest,
    SettingsUpdate,
    SpeciesReferenceCreate,
    TabularAnalyzeRequest,
    VerifyInvestigationRequest,
)
from backend.services import (
    analyze_and_store_audio,
    analyze_and_store_image,
    get_clusters_payload,
    get_settings_dict,
    late_fusion_multimodal,
    next_observation_code,
    run_challenge_for_observation,
    seed_initial_data,
    update_settings_dict,
)

app = FastAPI(
    title="EchoTrace — Biodiversity Intelligence Platform API",
    description="Multimodal AI for Biodiversity Discovery & Unknown Species Recognition",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    init_db()
    db = next(get_db())
    try:
        seed_initial_data(db)
    finally:
        db.close()


def _obs_to_dict(o: Observation, include_heavy: bool = False) -> Dict[str, Any]:
    data = {
        "id": o.id,
        "observation_code": o.observation_code,
        "modality": o.modality,
        "source_file": o.source_file,
        "file_hash": o.file_hash,
        "station_id": o.station_id,
        "latitude": o.latitude,
        "longitude": o.longitude,
        "timestamp": o.timestamp,
        "habitat": o.habitat,
        "temperature": o.temperature,
        "humidity": o.humidity,
        "device": o.device,
        "notes": o.notes,
        "decision": o.decision,
        "predicted_category": o.predicted_category,
        "candidate_species": o.candidate_species,
        "model_score": o.model_score,
        "calibrated_confidence": o.calibrated_confidence,
        "novelty_score": o.novelty_score,
        "distance_to_centroid": o.distance_to_centroid,
        "score_floor": o.score_floor,
        "distance_threshold": o.distance_threshold,
        "signal_quality": o.signal_quality,
        "recommended_action": o.recommended_action,
        "priority_score": o.priority_score,
        "review_status": o.review_status,
        "verified_label": o.verified_label,
        "investigation_id": o.investigation_id,
        "is_duplicate": o.is_duplicate,
        "duplicate_of_id": o.duplicate_of_id,
        "model_version": o.model_version,
        "created_at": o.created_at.isoformat() if o.created_at else None,
        "has_media": bool(o.stored_path and Path(o.stored_path).exists()),
    }
    if include_heavy:
        data.update({
            "segments": json.loads(o.segments_json) if o.segments_json else None,
            "evidence": json.loads(o.evidence_json) if o.evidence_json else None,
            "hypotheses": json.loads(o.hypotheses_json) if o.hypotheses_json else [],
            "challenge": json.loads(o.challenge_json) if o.challenge_json else None,
            "quality_details": json.loads(o.quality_details_json) if o.quality_details_json else None,
            "detections": json.loads(o.detections_json) if o.detections_json else [],
            "priority_breakdown": json.loads(o.priority_breakdown_json) if o.priority_breakdown_json else None,
        })
    return data


def _parse_metadata_form(metadata_json: Optional[str]) -> Dict[str, Any]:
    if not metadata_json:
        return {}
    try:
        parsed = json.loads(metadata_json)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _save_upload(upload: UploadFile) -> Path:
    ext = Path(upload.filename or "file").suffix.lower()
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    with open(dest, "wb") as f:
        f.write(upload.file.read())
    return dest


@app.get("/health")
def health(db: Session = Depends(get_db)):
    obs_count = db.query(Observation).count()
    case_count = db.query(InvestigationCase).count()
    return {
        "status": "ok",
        "service": "echotrace-api",
        "observations_count": obs_count,
        "investigations_count": case_count,
    }


@app.get("/models/status")
def models_status():
    classifiers = {}
    for task in ("audio", "image", "frog"):
        p = ROOT_DIR / f"{task}_model.npz"
        available = p.exists()
        classes = []
        if available:
            try:
                classes = [str(c) for c in REGISTRY.get_classifier(task)["classes"]]
            except Exception:
                available = False
        classifiers[task] = {"available": available, "classes": classes, "path": str(p.name)}
    return {
        "classifiers": classifiers,
        "encoders": REGISTRY.get_encoder_status(),
        "device": "CPU (ONNX Runtime CPUExecutionProvider)",
    }


@app.post("/analyze/audio")
def analyze_audio_endpoint(
    file: UploadFile = File(...),
    metadata: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in AUDIO_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format '{ext}'. Supported: {sorted(AUDIO_EXTENSIONS)}")
    saved = _save_upload(file)
    try:
        obs = analyze_and_store_audio(db, saved, file.filename or saved.name, _parse_metadata_form(metadata))
        return _obs_to_dict(obs, include_heavy=True)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Audio analysis failed: {e}")


@app.post("/analyze/image")
def analyze_image_endpoint(
    file: UploadFile = File(...),
    metadata: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported image format '{ext}'. Supported: {sorted(IMAGE_EXTENSIONS)}")
    saved = _save_upload(file)
    try:
        obs = analyze_and_store_image(db, saved, file.filename or saved.name, _parse_metadata_form(metadata))
        return _obs_to_dict(obs, include_heavy=True)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Image analysis failed: {e}")


@app.post("/analyze/batch")
def analyze_batch_endpoint(
    files: List[UploadFile] = File(...),
    metadata: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    meta = _parse_metadata_form(metadata)
    results = []
    errors = []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        saved = _save_upload(f)
        try:
            if ext in AUDIO_EXTENSIONS:
                obs = analyze_and_store_audio(db, saved, f.filename or saved.name, meta)
                results.append(_obs_to_dict(obs, include_heavy=True))
            elif ext in IMAGE_EXTENSIONS:
                obs = analyze_and_store_image(db, saved, f.filename or saved.name, meta)
                results.append(_obs_to_dict(obs, include_heavy=True))
            elif ext in TABULAR_EXTENSIONS:
                # Parse CSV/JSON rows as metadata/tabular observations
                raw_text = saved.read_text(encoding="utf-8-sig")
                rows = list(csv.DictReader(io.StringIO(raw_text))) if ext == ".csv" else json.loads(raw_text)
                if not isinstance(rows, list):
                    rows = [rows]
                results.append({"file": f.filename, "modality": "tabular", "row_count": len(rows), "preview": rows[:5]})
            else:
                errors.append({"file": f.filename, "error": f"Unsupported extension '{ext}'"})
        except Exception as e:
            errors.append({"file": f.filename, "error": str(e)})
    return {"processed": len(results), "failed": len(errors), "results": results, "errors": errors}


@app.post("/analyze/metadata")
def analyze_metadata_endpoint(req: TabularAnalyzeRequest, db: Session = Depends(get_db)):
    """Flexible CSV/JSON metadata & tabular feature ingestion (supports unknown column names via mapping)."""
    cfg = get_settings_dict(db)
    mapping = req.column_mapping or {}
    created = []
    for idx, row in enumerate(req.rows[:200]):
        mapped = {mapping.get(k, k): v for k, v in row.items()}
        # Check if 22 frog MFCC features are present
        numeric_vals = []
        for k, v in mapped.items():
            if k.lower().startswith("mfcc"):
                try:
                    numeric_vals.append(float(v))
                except Exception:
                    pass
        if len(numeric_vals) == 22:
            model = REGISTRY.get_classifier("frog")
            sc = score_embedding(model, np.array(numeric_vals, dtype=float), cfg)
            quality = {"quality_score": 0.85, "warnings": []}
            hyps = build_competing_hypotheses(sc, quality, [], 1, None, mapped)
            prio = compute_priority_heuristic(sc["novelty_score"], 0.85, sc["predicted_category"], 1, None, mapped, cfg.get("priority_weights"))
            obs = Observation(
                observation_code=next_observation_code(db),
                modality="tabular",
                source_file=str(mapped.get("file") or mapped.get("source") or f"tabular_row_{idx+1}"),
                station_id=str(mapped.get("station_id") or req.station_id or "") or None,
                latitude=float(mapped["latitude"]) if mapped.get("latitude") not in (None, "") else None,
                longitude=float(mapped["longitude"]) if mapped.get("longitude") not in (None, "") else None,
                timestamp=str(mapped.get("timestamp") or datetime.now(timezone.utc).isoformat()),
                habitat=str(mapped.get("habitat") or req.habitat or "") or None,
                notes=str(mapped.get("notes") or "") or None,
                decision=sc["decision"],
                predicted_category=sc["predicted_category"],
                candidate_species=sc["candidate_species"],
                model_score=sc["model_score"],
                novelty_score=sc["novelty_score"],
                distance_to_centroid=sc["distance_to_centroid"],
                score_floor=sc["score_floor"],
                distance_threshold=sc["distance_threshold"],
                signal_quality=0.85,
                recommended_action="Tabular acoustic feature inference completed.",
                embedding_json=json.dumps(sc["normalized_embedding"]),
                evidence_json=json.dumps({"alternatives": sc["alternatives"]}),
                hypotheses_json=json.dumps(hyps),
                priority_score=prio["priority_score"],
                priority_breakdown_json=json.dumps(prio),
            )
            db.add(obs)
            db.flush()
            created.append(_obs_to_dict(obs))
        else:
            # Metadata-only observation record (graceful handling for surprise datasets)
            obs = Observation(
                observation_code=next_observation_code(db),
                modality="tabular",
                source_file=str(mapped.get("file") or mapped.get("source") or f"metadata_row_{idx+1}"),
                station_id=str(mapped.get("station_id") or req.station_id or "") or None,
                latitude=float(mapped["latitude"]) if mapped.get("latitude") not in (None, "") else None,
                longitude=float(mapped["longitude"]) if mapped.get("longitude") not in (None, "") else None,
                timestamp=str(mapped.get("timestamp") or datetime.now(timezone.utc).isoformat()),
                habitat=str(mapped.get("habitat") or req.habitat or "") or None,
                notes=str(mapped.get("notes") or json.dumps(mapped))[:500],
                decision="AMBIGUOUS_OBSERVATION",
                predicted_category=str(mapped.get("label") or "metadata_only"),
                signal_quality=0.5,
                novelty_score=0.5,
                recommended_action="Metadata-only record ingested; attach audio or image media for biological inference.",
            )
            db.add(obs)
            db.flush()
            created.append(_obs_to_dict(obs))
    db.commit()
    return {"ingested": len(created), "observations": created}


@app.post("/analyze/multimodal")
def analyze_multimodal_endpoint(req: MultimodalAnalyzeRequest, db: Session = Depends(get_db)):
    try:
        return late_fusion_multimodal(db, req.observation_ids, req.notes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/challenge")
def challenge_endpoint(req: ChallengeRequest, db: Session = Depends(get_db)):
    obs = db.query(Observation).filter(Observation.id == req.observation_id).first()
    if not obs:
        raise HTTPException(status_code=404, detail="Observation not found")
    try:
        return run_challenge_for_observation(db, obs)
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/observations")
def list_observations(
    modality: Optional[str] = None,
    decision: Optional[str] = None,
    habitat: Optional[str] = None,
    limit: int = 200,
    db: Session = Depends(get_db),
):
    q = db.query(Observation).order_by(Observation.id.desc())
    if modality:
        q = q.filter(Observation.modality == modality)
    if decision:
        q = q.filter(Observation.decision == decision)
    if habitat:
        q = q.filter(Observation.habitat == habitat)
    rows = q.limit(limit).all()
    return [_obs_to_dict(r, include_heavy=False) for r in rows]


@app.get("/observations/{obs_id}")
def get_observation(obs_id: int, db: Session = Depends(get_db)):
    obs = db.query(Observation).filter(Observation.id == obs_id).first()
    if not obs:
        raise HTTPException(status_code=404, detail="Observation not found")
    return _obs_to_dict(obs, include_heavy=True)


@app.get("/observations/{obs_id}/media")
def get_observation_media(obs_id: int, db: Session = Depends(get_db)):
    obs = db.query(Observation).filter(Observation.id == obs_id).first()
    if not obs or not obs.stored_path or not Path(obs.stored_path).exists():
        raise HTTPException(status_code=404, detail="Media file not found")
    return FileResponse(obs.stored_path, filename=obs.source_file or Path(obs.stored_path).name)


@app.get("/clusters")
def get_clusters(modality: str = "audio", method: str = "pca", db: Session = Depends(get_db)):
    if modality not in ("audio", "image"):
        raise HTTPException(status_code=400, detail="Modality must be 'audio' or 'image'")
    return get_clusters_payload(db, modality=modality, method=method)


@app.get("/investigations")
def list_investigations(status: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(InvestigationCase).order_by(InvestigationCase.priority_score.desc(), InvestigationCase.id.desc())
    if status:
        q = q.filter(InvestigationCase.status == status)
    cases = q.all()
    out = []
    for c in cases:
        obs_list = db.query(Observation).filter(Observation.investigation_id == c.id).all()
        out.append({
            "id": c.id,
            "case_code": c.case_code,
            "modality": c.modality,
            "title": c.title,
            "status": c.status,
            "priority_score": c.priority_score,
            "priority_breakdown": json.loads(c.priority_breakdown_json) if c.priority_breakdown_json else None,
            "first_detected": c.first_detected.isoformat() if c.first_detected else None,
            "latest_detected": c.latest_detected.isoformat() if c.latest_detected else None,
            "occurrence_count": c.occurrence_count,
            "stations": json.loads(c.stations_json or "[]"),
            "nearest_reference": c.nearest_reference,
            "recommended_action": c.recommended_action,
            "verified_label": c.verified_label,
            "notes": c.notes,
            "observation_count": len(obs_list),
        })
    return out


@app.get("/investigations/{case_id}")
def get_investigation(case_id: int, db: Session = Depends(get_db)):
    c = db.query(InvestigationCase).filter(InvestigationCase.id == case_id).first()
    if not c:
        raise HTTPException(status_code=404, detail="Investigation case not found")
    obs_list = db.query(Observation).filter(Observation.investigation_id == c.id).all()
    return {
        "id": c.id,
        "case_code": c.case_code,
        "modality": c.modality,
        "title": c.title,
        "status": c.status,
        "priority_score": c.priority_score,
        "priority_breakdown": json.loads(c.priority_breakdown_json) if c.priority_breakdown_json else None,
        "first_detected": c.first_detected.isoformat() if c.first_detected else None,
        "latest_detected": c.latest_detected.isoformat() if c.latest_detected else None,
        "occurrence_count": c.occurrence_count,
        "stations": json.loads(c.stations_json or "[]"),
        "nearest_reference": c.nearest_reference,
        "novelty_evidence": json.loads(c.novelty_evidence_json) if c.novelty_evidence_json else None,
        "competing_hypotheses": json.loads(c.competing_hypotheses_json) if c.competing_hypotheses_json else [],
        "recommended_action": c.recommended_action,
        "verified_label": c.verified_label,
        "notes": c.notes,
        "observations": [_obs_to_dict(o, include_heavy=True) for o in obs_list],
    }


@app.post("/investigations/{case_id}/verify")
def verify_investigation(case_id: int, req: VerifyInvestigationRequest, db: Session = Depends(get_db)):
    c = db.query(InvestigationCase).filter(InvestigationCase.id == case_id).first()
    if not c:
        raise HTTPException(status_code=404, detail="Investigation case not found")

    if req.action == "add_note":
        c.notes = ((c.notes + "\n") if c.notes else "") + (req.notes or "")
        db.commit()
        return {"status": "updated", "case_code": c.case_code}

    if req.action == "dismiss":
        c.status = "closed"
        db.commit()
        return {"status": "closed", "case_code": c.case_code}

    if req.action == "mark_interference":
        c.status = "interference"
        c.verified_label = req.interference_category or "environmental_interference"
        if c.representative_embedding_json:
            db.add(
                NegativeEvidence(
                    label=req.verified_label or "Verified interference",
                    category=req.interference_category or "environmental",
                    modality=c.modality,
                    notes=req.notes or f"Promoted from {c.case_code}",
                    embedding_json=c.representative_embedding_json,
                )
            )
        for o in db.query(Observation).filter(Observation.investigation_id == c.id).all():
            o.review_status = "interference"
            o.verified_label = c.verified_label
        db.commit()
        return {"status": "interference_recorded", "case_code": c.case_code}

    if req.action == "verify_species":
        if not req.verified_label:
            raise HTTPException(status_code=400, detail="verified_label is required")
        c.status = "verified_species"
        c.verified_label = req.verified_label
        if req.notes:
            c.notes = ((c.notes + "\n") if c.notes else "") + req.notes

        # Add or update SpeciesReference
        ref = db.query(SpeciesReference).filter(SpeciesReference.name == req.verified_label).first()
        if not ref:
            ref = SpeciesReference(
                name=req.verified_label,
                scientific_name=req.scientific_name,
                taxonomy=req.taxonomy,
                modality=c.modality,
                habitat=req.habitat,
                description=f"Expert-verified from investigation {c.case_code}",
                verified_count=c.occurrence_count,
                model_supported=True,
                centroid_json=c.representative_embedding_json,
                source_attribution="EchoTrace Expert Verification",
            )
            db.add(ref)
        else:
            ref.verified_count += c.occurrence_count

        # Update linked observations & check historical unfamiliar observations for Discovery Memory matches
        matching_historical = []
        if c.representative_embedding_json:
            rep = np.asarray(json.loads(c.representative_embedding_json), dtype=float)
            rep_n = np.linalg.norm(rep) + 1e-8
            others = db.query(Observation).filter(Observation.modality == c.modality, Observation.investigation_id != c.id).all()
            for o in others:
                if not o.embedding_json:
                    continue
                emb = np.asarray(json.loads(o.embedding_json), dtype=float)
                if emb.shape != rep.shape:
                    continue
                sim = float(np.dot(rep, emb) / (rep_n * (np.linalg.norm(emb) + 1e-8)))
                if sim >= 0.78:
                    matching_historical.append({"observation_id": o.id, "observation_code": o.observation_code, "similarity": round(sim, 4)})

        for o in db.query(Observation).filter(Observation.investigation_id == c.id).all():
            o.review_status = "verified"
            o.verified_label = req.verified_label

        db.commit()
        return {
            "status": "verified",
            "case_code": c.case_code,
            "verified_label": req.verified_label,
            "matching_historical_records": matching_historical,
        }

    if req.action == "merge" and req.target_case_id:
        target = db.query(InvestigationCase).filter(InvestigationCase.id == req.target_case_id).first()
        if not target:
            raise HTTPException(status_code=404, detail="Target case not found")
        for o in db.query(Observation).filter(Observation.investigation_id == c.id).all():
            o.investigation_id = target.id
        target.occurrence_count += c.occurrence_count
        c.status = "closed"
        c.notes = ((c.notes + "\n") if c.notes else "") + f"Merged into {target.case_code}"
        db.commit()
        return {"status": "merged", "target_case_code": target.case_code}

    raise HTTPException(status_code=400, detail=f"Unsupported action '{req.action}'")


@app.get("/species")
def list_species(db: Session = Depends(get_db)):
    rows = db.query(SpeciesReference).order_by(SpeciesReference.name.asc()).all()
    return [
        {
            "id": r.id,
            "name": r.name,
            "scientific_name": r.scientific_name,
            "taxonomy": r.taxonomy,
            "modality": r.modality,
            "habitat": r.habitat,
            "description": r.description,
            "verified_count": r.verified_count,
            "model_supported": r.model_supported,
            "is_interference": r.is_interference,
            "source_attribution": r.source_attribution,
        }
        for r in rows
    ]


@app.post("/species/reference")
def add_species_reference(req: SpeciesReferenceCreate, db: Session = Depends(get_db)):
    existing = db.query(SpeciesReference).filter(SpeciesReference.name == req.name).first()
    if existing:
        raise HTTPException(status_code=409, detail=f"Species '{req.name}' already exists in library")
    centroid_json = None
    if req.observation_id:
        obs = db.query(Observation).filter(Observation.id == req.observation_id).first()
        if obs and obs.embedding_json:
            centroid_json = obs.embedding_json
            obs.review_status = "verified"
            obs.verified_label = req.name
    ref = SpeciesReference(
        name=req.name,
        scientific_name=req.scientific_name,
        taxonomy=req.taxonomy,
        modality=req.modality,
        habitat=req.habitat,
        description=req.description,
        verified_count=1 if req.observation_id else 0,
        model_supported=bool(centroid_json),
        centroid_json=centroid_json,
        source_attribution=req.source_attribution or "Expert-added reference",
    )
    db.add(ref)
    db.commit()
    db.refresh(ref)
    return {"id": ref.id, "name": ref.name, "status": "created"}


@app.get("/negative-evidence")
def list_negative_evidence(db: Session = Depends(get_db)):
    rows = db.query(NegativeEvidence).order_by(NegativeEvidence.id.desc()).all()
    return [
        {
            "id": r.id,
            "label": r.label,
            "category": r.category,
            "modality": r.modality,
            "source_file": r.source_file,
            "notes": r.notes,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@app.get("/metrics")
def get_metrics():
    out = {}
    for task in ("audio", "image", "frog"):
        p = ROOT_DIR / f"{task}_metrics.json"
        if p.exists():
            out[task] = json.loads(p.read_text())
    return out


@app.post("/benchmark")
def run_benchmark(req: BenchmarkRequest, db: Session = Depends(get_db)):
    try:
        res = run_benchmark_evaluation(req.task, req.stress_test, req.intensity)
        db.add(
            BenchmarkRun(
                task=req.task,
                approach="logistic_regression_vs_centroid_distance",
                stress_test_name=req.stress_test or "none",
                metrics_json=json.dumps(res),
            )
        )
        db.commit()
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/settings")
def get_settings(db: Session = Depends(get_db)):
    return get_settings_dict(db)


@app.put("/settings")
def put_settings(req: SettingsUpdate, db: Session = Depends(get_db)):
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    return update_settings_dict(db, updates)
