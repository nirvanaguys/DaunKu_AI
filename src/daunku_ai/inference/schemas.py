"""Structured Pydantic schemas for DaunKu AI inference responses (Stage 11)."""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class TerminalResultState(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    NOT_A_PLANT = "NOT_A_PLANT"
    SPECIES_UNCERTAIN = "SPECIES_UNCERTAIN"
    OUT_OF_PATHOLOGY_SCOPE = "OUT_OF_PATHOLOGY_SCOPE"
    HEALTHY = "HEALTHY"
    UNCERTAIN_DISEASE = "UNCERTAIN_DISEASE"
    DISEASE_INDICATION = "DISEASE_INDICATION"


class DetectionState(str, Enum):
    DETECTION_SUCCEEDED = "DETECTION_SUCCEEDED"
    DETECTION_NOT_AVAILABLE = "DETECTION_NOT_AVAILABLE"
    DETECTION_SKIPPED = "DETECTION_SKIPPED"


class CandidateScore(BaseModel):
    label: str
    display_name_id: Optional[str] = None
    score: float = Field(..., ge=0.0, le=1.0)
    pathology_supported: Optional[bool] = None


class PlantPrediction(BaseModel):
    label: Optional[str] = None
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    normalized_entropy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top1_top2_margin: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    is_confident: bool = False
    pathology_supported: Optional[bool] = None
    care_group: Optional[str] = None
    top_candidates: List[CandidateScore] = Field(default_factory=list)


class ConditionPrediction(BaseModel):
    label: str
    prob_unhealthy: float = Field(..., ge=0.0, le=1.0)
    prob_healthy: float = Field(..., ge=0.0, le=1.0)
    decision_threshold: float
    score: float = Field(..., ge=0.0, le=1.0)


class DiseasePrediction(BaseModel):
    label: Optional[str] = None
    display_name_id: Optional[str] = None
    category: Optional[str] = None
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    normalized_entropy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top1_top2_margin: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    reliability_tier: Optional[str] = None
    is_confident: bool = False
    gating_applied: str = "none"
    top_candidates: List[CandidateScore] = Field(default_factory=list)


class BoundingBoxItem(BaseModel):
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_xyxy: List[float] = Field(..., min_length=4, max_length=4)


class DetectionMetadata(BaseModel):
    detection_state: DetectionState
    num_boxes: int = 0
    boxes: List[BoundingBoxItem] = Field(default_factory=list)


class CareRecommendationPayload(BaseModel):
    title_id: str
    message_id: str
    care_group_name_id: Optional[str] = None
    visual_symptoms: Optional[str] = None
    possible_causes: List[str] = Field(default_factory=list)
    care_actions: List[str] = Field(default_factory=list)
    similarity_warning: Optional[str] = None
    when_to_escalate: Optional[str] = None
    source_refs: List[str] = Field(default_factory=list)


class InputValidationInfo(BaseModel):
    is_valid: bool
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    format: Optional[str] = None


class GatekeeperMetadata(BaseModel):
    is_plant_passed: bool = True
    decision_source: str = "passed"
    reason_code: Optional[str] = None
    max_cosine_sim: Optional[float] = None
    raw_max_logit: Optional[float] = None
    coco_detected_objects: List[str] = Field(default_factory=list)
    coco_top_non_plant_conf: Optional[float] = None
    coco_top_non_plant_area_ratio: Optional[float] = None


class InferenceResponse(BaseModel):
    status: str
    model_version: str
    result_state: TerminalResultState
    recommendation_status: str
    validation: InputValidationInfo
    gatekeeper: Optional[GatekeeperMetadata] = None
    plant: Optional[PlantPrediction] = None
    condition: Optional[ConditionPrediction] = None
    disease: Optional[DiseasePrediction] = None
    detection: DetectionMetadata
    care_recommendation: Optional[CareRecommendationPayload] = None
    disclaimer: str
