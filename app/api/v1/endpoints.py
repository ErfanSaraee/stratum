"""FastAPI v1 endpoints for XGBoost prompt routing, MLOps model retraining, PSI drift, and FinOps."""

import uuid
import pandas as pd
from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.db.session import get_db_session
from app.ml.drift_monitor import drift_monitor
from app.ml.feature_engineering import FEATURE_COLUMNS
from app.ml.router_engine import ml_router_engine
from app.models.telemetry import (
    LLMTier,
    MLModelRegistryRecord,
    RoutingTelemetryLog,
)
from app.schemas.routing import (
    DriftReportResponse,
    FinOpsAnalyticsResponse,
    ModelTrainingMetricsResponse,
    PromptRoutingRequest,
    RoutingDecisionResponse,
)

logger = get_logger(__name__)
router = APIRouter()


@router.post(
    "/router/predict",
    response_model=RoutingDecisionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Predict optimal LLM tier, p95 latency, anomaly status, and FinOps savings",
)
async def predict_and_log_route(
    payload: PromptRoutingRequest,
    session: AsyncSession = Depends(get_db_session),
) -> RoutingDecisionResponse:
    """
    Execute real-time feature extraction, XGBoost classification/regression, and IsolationForest
    anomaly detection, persisting the telemetry record for FinOps and PSI drift auditing.
    """
    telemetry_id = str(uuid.uuid4())
    decision = ml_router_engine.predict_route(
        request=payload, telemetry_id=telemetry_id)
    feat = decision.extracted_features

    log_record = RoutingTelemetryLog(
        id=telemetry_id,
        prompt_preview=payload.prompt[:250],
        domain_category=decision.domain_category,
        estimated_tokens=int(feat.estimated_input_tokens +
                             feat.expected_output_tokens),
        code_density_score=feat.code_syntax_density,
        math_logic_density=feat.math_logic_keyword_density,
        structural_complexity=feat.structural_nesting_score,
        feature_vector=feat.model_dump(mode="json"),
        selected_tier=decision.selected_tier,
        recommended_model_name=decision.recommended_model_name,
        routing_confidence=decision.routing_confidence,
        tier_probabilities=decision.tier_probabilities,
        predicted_latency_ms=decision.predicted_latency_ms,
        is_anomaly=decision.is_anomaly,
        anomaly_score=decision.anomaly_score,
        estimated_cost_usd=decision.estimated_cost_usd,
        baseline_frontier_cost_usd=decision.baseline_frontier_cost_usd,
        cost_saved_usd=decision.cost_saved_usd,
    )

    session.add(log_record)
    await session.commit()
    return decision


@router.get(
    "/models/metrics",
    response_model=ModelTrainingMetricsResponse,
    summary="Get active XGBoost & IsolationForest evaluation metrics and feature importances",
)
async def get_active_model_metrics() -> ModelTrainingMetricsResponse:
    """Return Accuracy, Macro-F1, ROC-AUC, Latency MAE, R2, and feature importances."""
    return ml_router_engine.get_current_metrics()


@router.post(
    "/models/retrain",
    response_model=ModelTrainingMetricsResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Trigger MLOps retraining pipeline for XGBoost and IsolationForest models",
)
async def trigger_model_retraining(
    n_samples: int = Query(default=2500, ge=500, le=20000),
    session: AsyncSession = Depends(get_db_session),
) -> ModelTrainingMetricsResponse:
    """Retrain the ML routing bundle, persist artifacts via Joblib, and record registry metadata."""
    logger.info("Triggering MLOps model retraining on %d samples...", n_samples)
    metrics = ml_router_engine.train_and_persist(n_samples=n_samples)

    registry_entry = MLModelRegistryRecord(
        model_version=metrics.model_version,
        training_samples=metrics.training_samples,
        classifier_accuracy=metrics.classifier_accuracy,
        classifier_macro_f1=metrics.classifier_macro_f1,
        classifier_roc_auc_ovr=metrics.classifier_roc_auc_ovr,
        regressor_mae_ms=metrics.regressor_mae_ms,
        regressor_r2_score=metrics.regressor_r2_score,
        feature_importances=metrics.feature_importances,
        artifact_path=metrics.artifact_path,
        trained_at=metrics.trained_at,
    )
    session.add(registry_entry)
    await session.commit()
    return metrics


@router.get(
    "/observability/drift",
    response_model=DriftReportResponse,
    summary="Compute Population Stability Index (PSI) data drift across prompt features",
)
async def evaluate_data_drift(
    simulate_severe_drift: bool = Query(
        default=False,
        description="Simulate a production covariate shift surge to test PSI drift alerts.",
    ),
    session: AsyncSession = Depends(get_db_session),
) -> DriftReportResponse:
    """Compare baseline training distribution against live telemetry (or simulated shift)."""
    baseline_df = ml_router_engine.get_baseline_dataframe()

    if not simulate_severe_drift:
        stmt = (
            select(RoutingTelemetryLog)
            .order_by(RoutingTelemetryLog.created_at.desc())
            .limit(300)
        )
        result = await session.execute(stmt)
        rows = list(result.scalars().all())
        if len(rows) >= 25:
            current_df = pd.DataFrame(
                [r.feature_vector for r in rows], columns=FEATURE_COLUMNS
            )
            return drift_monitor.evaluate_drift(
                baseline_df=baseline_df, current_df=current_df
            )

    current_df = drift_monitor.simulate_production_window(
        baseline_df=baseline_df,
        inject_severe_drift=simulate_severe_drift,
        n_samples=300,
    )
    return drift_monitor.evaluate_drift(baseline_df=baseline_df, current_df=current_df)


@router.get(
    "/finops/analytics",
    response_model=FinOpsAnalyticsResponse,
    summary="Retrieve aggregated FinOps token cost savings and routing distribution",
)
async def get_finops_analytics(
    session: AsyncSession = Depends(get_db_session),
) -> FinOpsAnalyticsResponse:
    """Aggregate cost savings, latency averages, anomaly counts, and tier distribution."""
    stmt = select(RoutingTelemetryLog).order_by(
        RoutingTelemetryLog.created_at.desc())
    result = await session.execute(stmt)
    logs = list(result.scalars().all())

    tier_counts = {
        LLMTier.TIER_1_LOCAL_SMALL.value: 0,
        LLMTier.TIER_2_BALANCED_FLASH.value: 0,
        LLMTier.TIER_3_FRONTIER_REASONING.value: 0,
    }

    if not logs:
        return FinOpsAnalyticsResponse(
            total_requests_routed=0,
            total_estimated_cost_usd=0.0,
            total_baseline_frontier_cost_usd=0.0,
            total_cost_saved_usd=0.0,
            average_savings_pct=0.0,
            average_predicted_latency_ms=0.0,
            anomalies_detected_count=0,
            tier_distribution=tier_counts,
            recent_logs=[],
        )

    total_est = sum(r.estimated_cost_usd for r in logs)
    total_base = sum(r.baseline_frontier_cost_usd for r in logs)
    total_saved = sum(r.cost_saved_usd for r in logs)
    avg_savings_pct = (total_saved / total_base *
                       100.0) if total_base > 0 else 0.0
    avg_latency = sum(r.predicted_latency_ms for r in logs) / len(logs)
    anomalies = sum(1 for r in logs if r.is_anomaly)

    for r in logs:
        tier_key = r.selected_tier.value if hasattr(
            r.selected_tier, "value") else str(r.selected_tier)
        tier_counts[tier_key] = tier_counts.get(tier_key, 0) + 1

    recent_preview = [
        {
            "id": r.id[:8],
            "domain": r.domain_category,
            "tier": r.selected_tier.value,
            "confidence": r.routing_confidence,
            "latency_ms": r.predicted_latency_ms,
            "cost_saved_usd": r.cost_saved_usd,
            "is_anomaly": r.is_anomaly,
        }
        for r in logs[:10]
    ]

    return FinOpsAnalyticsResponse(
        total_requests_routed=len(logs),
        total_estimated_cost_usd=round(total_est, 6),
        total_baseline_frontier_cost_usd=round(total_base, 6),
        total_cost_saved_usd=round(total_saved, 6),
        average_savings_pct=round(avg_savings_pct, 2),
        average_predicted_latency_ms=round(avg_latency, 2),
        anomalies_detected_count=anomalies,
        tier_distribution=tier_counts,
        recent_logs=recent_preview,
    )
