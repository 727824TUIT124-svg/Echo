from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from backend.config import DB_PATH

SQLALCHEMY_DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def utcnow():
    return datetime.now(timezone.utc)


class Observation(Base):
    __tablename__ = "observations"

    id = Column(Integer, primary_key=True, index=True)
    observation_code = Column(String(64), unique=True, index=True, nullable=False)
    modality = Column(String(32), index=True, nullable=False)  # audio | image | tabular | multimodal
    source_file = Column(String(512), nullable=True)
    stored_path = Column(String(512), nullable=True)
    file_hash = Column(String(128), index=True, nullable=True)

    # Ecological & environmental metadata
    station_id = Column(String(128), index=True, nullable=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    timestamp = Column(String(64), nullable=True)
    habitat = Column(String(128), nullable=True)
    temperature = Column(Float, nullable=True)
    humidity = Column(Float, nullable=True)
    device = Column(String(128), nullable=True)
    notes = Column(Text, nullable=True)

    # Inference outputs
    decision = Column(String(64), index=True, nullable=False)
    predicted_category = Column(String(128), nullable=True)
    candidate_species = Column(String(128), nullable=True)
    model_score = Column(Float, nullable=True)
    calibrated_confidence = Column(Float, nullable=True)
    novelty_score = Column(Float, nullable=True)
    distance_to_centroid = Column(Float, nullable=True)
    score_floor = Column(Float, nullable=True)
    distance_threshold = Column(Float, nullable=True)
    signal_quality = Column(Float, nullable=True)
    recommended_action = Column(String(256), nullable=True)

    # Structured JSON payloads
    embedding_json = Column(Text, nullable=True)
    segments_json = Column(Text, nullable=True)
    evidence_json = Column(Text, nullable=True)
    hypotheses_json = Column(Text, nullable=True)
    challenge_json = Column(Text, nullable=True)
    quality_details_json = Column(Text, nullable=True)
    detections_json = Column(Text, nullable=True)

    # Priority & investigation
    priority_score = Column(Float, nullable=True)
    priority_breakdown_json = Column(Text, nullable=True)
    review_status = Column(String(64), default="pending")  # pending | verified | interference | dismissed
    verified_label = Column(String(128), nullable=True)
    investigation_id = Column(Integer, index=True, nullable=True)
    is_duplicate = Column(Boolean, default=False)
    duplicate_of_id = Column(Integer, nullable=True)
    group_id = Column(String(128), nullable=True)
    model_version = Column(String(64), default="echotrace-v1.0-baseline")
    created_at = Column(DateTime(timezone=True), default=utcnow)


class InvestigationCase(Base):
    __tablename__ = "investigation_cases"

    id = Column(Integer, primary_key=True, index=True)
    case_code = Column(String(32), unique=True, index=True, nullable=False)  # ECH-U-0001
    modality = Column(String(32), nullable=False)
    title = Column(String(256), nullable=False)
    status = Column(String(64), default="open")  # open | in_review | verified_species | interference | closed
    priority_score = Column(Float, default=0.0)
    priority_breakdown_json = Column(Text, nullable=True)
    first_detected = Column(DateTime(timezone=True), default=utcnow)
    latest_detected = Column(DateTime(timezone=True), default=utcnow)
    occurrence_count = Column(Integer, default=1)
    stations_json = Column(Text, default="[]")
    nearest_reference = Column(String(128), nullable=True)
    novelty_evidence_json = Column(Text, nullable=True)
    competing_hypotheses_json = Column(Text, nullable=True)
    recommended_action = Column(String(256), nullable=True)
    notes = Column(Text, nullable=True)
    verified_label = Column(String(128), nullable=True)
    representative_embedding_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class SpeciesReference(Base):
    __tablename__ = "species_references"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(128), unique=True, index=True, nullable=False)
    scientific_name = Column(String(128), nullable=True)
    taxonomy = Column(String(256), nullable=True)
    modality = Column(String(32), nullable=False)  # audio | image | tabular | multimodal
    habitat = Column(String(256), nullable=True)
    description = Column(Text, nullable=True)
    verified_count = Column(Integer, default=0)
    model_supported = Column(Boolean, default=True)
    is_interference = Column(Boolean, default=False)
    centroid_json = Column(Text, nullable=True)
    source_attribution = Column(String(256), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class NegativeEvidence(Base):
    __tablename__ = "negative_evidence"

    id = Column(Integer, primary_key=True, index=True)
    label = Column(String(128), nullable=False)
    category = Column(String(64), nullable=False)  # rain | wind | engine | distortion | human | mechanical
    modality = Column(String(32), nullable=False)
    source_file = Column(String(512), nullable=True)
    file_hash = Column(String(128), nullable=True)
    notes = Column(Text, nullable=True)
    embedding_json = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class BenchmarkRun(Base):
    __tablename__ = "benchmark_runs"

    id = Column(Integer, primary_key=True, index=True)
    task = Column(String(64), nullable=False)
    approach = Column(String(128), nullable=False)
    stress_test_name = Column(String(128), nullable=True)
    metrics_json = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class AppSetting(Base):
    __tablename__ = "app_settings"

    key = Column(String(128), primary_key=True)
    value_json = Column(Text, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class MultimodalLink(Base):
    __tablename__ = "multimodal_links"

    id = Column(Integer, primary_key=True, index=True)
    observation_ids_json = Column(Text, nullable=False)
    combined_decision = Column(String(64), nullable=False)
    explanation_json = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow)


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
