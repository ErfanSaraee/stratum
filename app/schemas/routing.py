"""Pydantic v2 schemas for ML prompt routing, model evaluation metrics, FinOps, and PSI data drift."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.models.telemetry import DriftStatus, LLMTier


class PromptRoutingRequest(BaseModel):
    """Input payload for predictive ML-driven LLM routing."""

    prompt: str = Field(
        ...,
        min_length=2,
        max_length=20000,
        description="Raw user prompt or system task to analyze and route.",
        examples=[
            "Write an asynchronous Python FastAPI middleware using Redis token-bucket rate limiting "
            "and prove its amortized time complexity O(1) under concurrent coroutines."
        ],
    )
    expected_output_tokens: int = Field(
        default=450,
        ge=16,
        le=8192,
        description="Estimated response generation token budget.",
    )
    latency_sla_ms: float = Field(
        default=2500.0,
        ge=100.0,
        le=30000.0,
        description="Maximum acceptable p95 latency SLA in milliseconds.",
    )


class ExtractedFeaturesSchema(BaseModel):
    """8-dimensional engineered feature vector extracted from the prompt and SLA context."""

    char_length: float
    word_count: float
    estimated_input_tokens: float
    expected_output_tokens: float
    code_syntax_density: float
    math_logic_keyword_density: float
    structural_nesting_score: float
    latency_sla_ms: float


class RoutingDecisionResponse(BaseModel):
    """Real-time ML routing prediction, latency estimate, anomaly audit, and FinOps cost savings."""

    model_config = ConfigDict(from_attributes=True)

    telemetry_id: str
    domain_category: str
    selected_tier: LLMTier
    recommended_model_name: str
    routing_confidence: float = Field(..., ge=0.0, le=1.0)
    tier_probabilities: dict[str, float]
    predicted_latency_ms: float
    sla_compliant: bool

    # Unsupervised Anomaly Detection (IsolationForest)
    is_anomaly: bool
    anomaly_score: float

    # FinOps Token Cost Breakdown (USD)
    estimated_cost_usd: float
    baseline_frontier_cost_usd: float
    cost_saved_usd: float
    savings_percentage: float

    extracted_features: ExtractedFeaturesSchema


class ModelTrainingMetricsResponse(BaseModel):
    """Evaluation report produced after training the XGBoost & IsolationForest pipeline."""

    model_config = ConfigDict(from_attributes=True)

    model_version: str
    training_samples: int
    classifier_accuracy: float
    classifier_macro_f1: float
    classifier_roc_auc_ovr: float
    regressor_mae_ms: float
    regressor_r2_score: float
    feature_importances: dict[str, float]
    artifact_path: str
    trained_at: datetime


class FeatureDriftDetail(BaseModel):
    """Population Stability Index (PSI) and distribution shift metrics for a single feature."""

    feature_name: str
    psi_score: float
    baseline_mean: float
    current_mean: float
    drift_status: DriftStatus


class DriftReportResponse(BaseModel):
    """Comprehensive MLOps Data Drift report across all engineered prompt features."""

    evaluated_samples: int
    overall_psi_score: float
    overall_status: DriftStatus
    retraining_recommended: bool
    feature_drift_breakdown: list[FeatureDriftDetail]
    generated_at: datetime


class FinOpsAnalyticsResponse(BaseModel):
    """Aggregated FinOps token cost savings and model tier distribution telemetry."""

    total_requests_routed: int
    total_estimated_cost_usd: float
    total_baseline_frontier_cost_usd: float
    total_cost_saved_usd: float
    average_savings_pct: float
    average_predicted_latency_ms: float
    anomalies_detected_count: int
    tier_distribution: dict[str, int]
    recent_logs: list[dict[str, Any]] = Field(default_factory=list, alias="recent_logs")
