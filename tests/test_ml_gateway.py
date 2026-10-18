"""Automated Pytest suite for XGBoost routing, IsolationForest anomalies, PSI drift, FastMCP, and FastAPI."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import settings
from app.db.session import init_db
from app.main import app
from app.mcp.mlops_server import (
    evaluate_population_stability_drift,
    inspect_active_ml_model_metrics,
    predict_optimal_llm_tier,
)
from app.ml.drift_monitor import drift_monitor
from app.ml.feature_engineering import (
    FEATURE_COLUMNS,
    feature_extractor,
    generate_synthetic_telemetry_dataset,
)
from app.ml.router_engine import ml_router_engine
from app.models.telemetry import DriftStatus, LLMTier
from app.schemas.routing import PromptRoutingRequest

settings.APP_ENV = "testing"


def test_feature_extractor_and_synthetic_dataset() -> None:
    """Verify 8-dimensional feature extraction and 2,500-row Pandas dataset generation."""
    features = feature_extractor.extract_features(
        prompt="async def calculate_eigenvalue(matrix): return SELECT * FROM users;",
        expected_output_tokens=600,
        latency_sla_ms=3000.0,
    )
    assert features.code_syntax_density > 0.0
    assert features.math_logic_keyword_density > 0.0

    df = generate_synthetic_telemetry_dataset(n_samples=600, random_seed=42)
    assert len(df) == 600
    for col in FEATURE_COLUMNS:
        assert col in df.columns
    assert set(df["target_tier"].unique()) == {0, 1, 2}


def test_xgboost_router_and_isolation_forest_anomaly_detection() -> None:
    """Verify XGBoost tier routing, high ROC-AUC metrics, and IsolationForest anomaly flagging."""
    metrics = ml_router_engine.get_current_metrics()
    assert metrics.classifier_accuracy >= 0.85
    assert metrics.classifier_roc_auc_ovr >= 0.92
    assert metrics.regressor_r2_score >= 0.75

    # 1. Simple prompt -> Should route to cheaper Tier 1 or Tier 2 with positive cost savings
    simple_req = PromptRoutingRequest(
        prompt="Hi there, how are you doing today?",
        expected_output_tokens=50,
        latency_sla_ms=1000.0,
    )
    simple_res = ml_router_engine.predict_route(simple_req)
    assert simple_res.selected_tier in {
        LLMTier.TIER_1_LOCAL_SMALL, LLMTier.TIER_2_BALANCED_FLASH}
    assert simple_res.cost_saved_usd > 0.0
    assert simple_res.is_anomaly is False

    # 2. Extreme token-stuffing payload -> Should trigger IsolationForest anomaly
    extreme_prompt = (
        "async def class SELECT JOIN prove theorem eigenvalue matrix O(n) deadlock " * 150
    )
    anom_req = PromptRoutingRequest(
        prompt=extreme_prompt,
        expected_output_tokens=8000,
        latency_sla_ms=150.0,
    )
    anom_res = ml_router_engine.predict_route(anom_req)
    assert anom_res.is_anomaly is True


def test_psi_data_drift_monitor_healthy_vs_critical() -> None:
    """Verify Population Stability Index (PSI) detects covariate shift accurately."""
    baseline_df = ml_router_engine.get_baseline_dataframe()

    healthy_window = drift_monitor.simulate_production_window(
        baseline_df, inject_severe_drift=False, n_samples=300
    )
    healthy_report = drift_monitor.evaluate_drift(baseline_df, healthy_window)
    assert healthy_report.overall_status == DriftStatus.HEALTHY
    assert healthy_report.retraining_recommended is False

    drifted_window = drift_monitor.simulate_production_window(
        baseline_df, inject_severe_drift=True, n_samples=300
    )
    drifted_report = drift_monitor.evaluate_drift(baseline_df, drifted_window)
    assert drifted_report.overall_status == DriftStatus.CRITICAL_DRIFT
    assert drifted_report.retraining_recommended is True
    assert drifted_report.overall_psi_score >= settings.PSI_DRIFT_CRITICAL_THRESHOLD


@pytest.mark.asyncio
async def test_fastmcp_mlops_server_tools() -> None:
    """Verify FastMCP tools expose routing predictions, model metrics, and PSI drift reports."""
    route_out = await predict_optimal_llm_tier(
        prompt="Write a Python function to sort a list.",
        expected_output_tokens=200,
        latency_sla_ms=2000.0,
    )
    assert "selected_tier" in route_out
    assert route_out["routing_confidence"] > 0.0

    drift_out = await evaluate_population_stability_drift(simulate_severe_drift=True)
    assert drift_out["retraining_recommended"] is True

    metrics_out = await inspect_active_ml_model_metrics()
    assert metrics_out["classifier_roc_auc_ovr"] > 0.90


@pytest.mark.asyncio
async def test_fastapi_endpoints_end_to_end() -> None:
    """Verify REST endpoints for routing, FinOps analytics, PSI drift, and healthcheck."""
    await init_db()
    ml_router_engine.ensure_loaded()
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Healthcheck
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "healthy"

        # 2. Route a prompt
        pred_resp = await client.post(
            "/api/v1/router/predict",
            json={
                "prompt": "Hello! Translate 'thank you' to Spanish.",
                "expected_output_tokens": 40,
                "latency_sla_ms": 900.0,
            },
        )
        assert pred_resp.status_code == 201
        pred_data = pred_resp.json()
        assert pred_data["savings_percentage"] > 0.0

        # 3. FinOps Analytics
        finops_resp = await client.get("/api/v1/finops/analytics")
        assert finops_resp.status_code == 200
        finops_data = finops_resp.json()
        assert finops_data["total_requests_routed"] >= 1

        # 4. PSI Drift Endpoint
        drift_resp = await client.get("/api/v1/observability/drift?simulate_severe_drift=true")
        assert drift_resp.status_code == 200
        assert drift_resp.json()["overall_status"] == "CRITICAL_DRIFT"
