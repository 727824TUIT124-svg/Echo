from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class MetadataInput(BaseModel):
    observation_id: Optional[str] = None
    station_id: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    timestamp: Optional[str] = None
    habitat: Optional[str] = None
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    device: Optional[str] = None
    notes: Optional[str] = None


class HypothesisItem(BaseModel):
    code: str
    name: str
    status: str  # supported | plausible | weak | contradicted | not_applicable
    score: float
    supporting_evidence: List[str]
    opposing_evidence: List[str]


class ChallengeVariantResult(BaseModel):
    variant_name: str
    description: str
    decision: str
    predicted_category: str
    model_score: float
    distance_to_centroid: float
    matches_original: bool
    notes: Optional[str] = None


class ChallengeResponse(BaseModel):
    observation_id: int
    modality: str
    original_decision: str
    original_category: str
    original_score: float
    stability_score: float
    verdict: str  # supported | uncertain | requires_investigation
    explanation: str
    variants: List[ChallengeVariantResult]
    interference_matches: List[Dict[str, Any]] = []


class ObservationSummary(BaseModel):
    id: int
    observation_code: str
    modality: str
    source_file: Optional[str] = None
    station_id: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    timestamp: Optional[str] = None
    habitat: Optional[str] = None
    decision: str
    predicted_category: Optional[str] = None
    candidate_species: Optional[str] = None
    model_score: Optional[float] = None
    calibrated_confidence: Optional[float] = None
    novelty_score: Optional[float] = None
    distance_to_centroid: Optional[float] = None
    signal_quality: Optional[float] = None
    priority_score: Optional[float] = None
    review_status: str = "pending"
    verified_label: Optional[str] = None
    investigation_id: Optional[int] = None
    is_duplicate: bool = False
    created_at: str


class MultimodalAnalyzeRequest(BaseModel):
    observation_ids: List[int]
    notes: Optional[str] = None


class ChallengeRequest(BaseModel):
    observation_id: int


class VerifyInvestigationRequest(BaseModel):
    action: str = Field(..., description="verify_species | mark_interference | add_note | merge | split | dismiss")
    verified_label: Optional[str] = None
    scientific_name: Optional[str] = None
    taxonomy: Optional[str] = None
    habitat: Optional[str] = None
    interference_category: Optional[str] = None
    notes: Optional[str] = None
    target_case_id: Optional[int] = None
    observation_ids_to_split: Optional[List[int]] = None


class SpeciesReferenceCreate(BaseModel):
    name: str
    scientific_name: Optional[str] = None
    taxonomy: Optional[str] = None
    modality: str = "multimodal"
    habitat: Optional[str] = None
    description: Optional[str] = None
    source_attribution: Optional[str] = None
    observation_id: Optional[int] = None


class BenchmarkRequest(BaseModel):
    task: str = "audio"  # audio | image | frog
    stress_test: Optional[str] = None  # none | noise | volume | blur | brightness | missing_meta | drop_modality | contradictory
    intensity: float = 0.25


class SettingsUpdate(BaseModel):
    audio_window_seconds: Optional[float] = None
    audio_overlap_seconds: Optional[float] = None
    max_audio_seconds: Optional[float] = None
    uncertainty_floor_override: Optional[float] = None
    distance_threshold_override: Optional[float] = None
    margin_override: Optional[float] = None
    clustering_eps: Optional[float] = None
    clustering_min_samples: Optional[int] = None
    similarity_threshold: Optional[float] = None
    negative_evidence_threshold: Optional[float] = None
    priority_weights: Optional[Dict[str, float]] = None


class TabularAnalyzeRequest(BaseModel):
    rows: List[Dict[str, Any]]
    column_mapping: Optional[Dict[str, str]] = None
    station_id: Optional[str] = None
    habitat: Optional[str] = None
