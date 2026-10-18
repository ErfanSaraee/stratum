"""SQLAlchemy 2.0 ORM models for LLM routing telemetry, FinOps savings, and ML model registry."""

import enum
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Enum, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


class LLMTier(str, enum.Enum):
    """Target LLM routing tiers classified by the XGBoost complexity router."""

    # e.g., Llama-3.3-8B / Qwen-7B (Fast, Ultra-Cheap)
    TIER_1_LOCAL_SMALL = "TIER_1_LOCAL_SMALL"
    # e.g., GPT-4o-mini / Gemini-2.5-Flash (Balanced)
    TIER_2_BALANCED_FLASH = "TIER_2_BALANCED_FLASH"
    # e.g., GPT-4o / Claude-3.7-Sonnet (Complex Reasoning/Code)
    TIER_3_FRONTIER_REASONING = "TIER_3_FRONTIER_REASONING"


class DriftStatus(str, enum.Enum):
    """Population Stability Index (PSI) data drift severity classification."""

    HEALTHY = "HEALTHY"                  # PSI < 0.10
    MODERATE_DRIFT = "MODERATE_DRIFT"    # 0.10 <= PSI < 0.25
    CRITICAL_DRIFT = "CRITICAL_DRIFT"    # PSI >= 0.25 (Retraining Recommended)


class RoutingTelemetryLog(Base):
    """Stores every prompt routing prediction, extracted features, latency, and FinOps cost savings."""

    __tablename__ = "routing_telemetry_logs"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    prompt_preview: Mapped[str] = mapped_column(Text, nullable=False)
    domain_category: Mapped[str] = mapped_column(
        String(80), nullable=False, index=True)

    # Extracted Numeric Feature Vector (Used for live PSI Drift calculation)
    estimated_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    code_density_score: Mapped[float] = mapped_column(Float, nullable=False)
    math_logic_density: Mapped[float] = mapped_column(Float, nullable=False)
    structural_complexity: Mapped[float] = mapped_column(Float, nullable=False)
    feature_vector: Mapped[dict[str, float]
                           ] = mapped_column(JSON, nullable=False)

    # XGBoost & IsolationForest Predictions
    selected_tier: Mapped[LLMTier] = mapped_column(
        Enum(LLMTier), nullable=False, index=True
    )
    recommended_model_name: Mapped[str] = mapped_column(
        String(100), nullable=False)
    routing_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    tier_probabilities: Mapped[dict[str, float]
                               ] = mapped_column(JSON, nullable=False)
    predicted_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)

    # Anomaly Detection (IsolationForest)
    is_anomaly: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)

    # FinOps Token Cost Accounting (USD)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_frontier_cost_usd: Mapped[float] = mapped_column(
        Float, nullable=False)
    cost_saved_usd: Mapped[float] = mapped_column(Float, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class MLModelRegistryRecord(Base):
    """Tracks trained XGBoost & IsolationForest model versions, evaluation metrics, and feature importances."""

    __tablename__ = "ml_model_registry"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    model_version: Mapped[str] = mapped_column(
        String(64), nullable=False, index=True)
    training_samples: Mapped[int] = mapped_column(Integer, nullable=False)

    # Classification Metrics (XGBoostClassifier)
    classifier_accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    classifier_macro_f1: Mapped[float] = mapped_column(Float, nullable=False)
    classifier_roc_auc_ovr: Mapped[float] = mapped_column(
        Float, nullable=False)

    # Regression Metrics (XGBoostRegressor - Latency Prediction)
    regressor_mae_ms: Mapped[float] = mapped_column(Float, nullable=False)
    regressor_r2_score: Mapped[float] = mapped_column(Float, nullable=False)

    # Explainability & Artifact Metadata
    feature_importances: Mapped[dict[str, float]
                                ] = mapped_column(JSON, nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(255), nullable=False)

    trained_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
