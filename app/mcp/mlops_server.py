"""FastMCP server exposing XGBoost LLM routing, FinOps cost estimation, and PSI drift tools."""

from typing import Any

from fastmcp import FastMCP

from app.core.config import settings
from app.core.logging import get_logger
from app.ml.drift_monitor import drift_monitor
from app.ml.router_engine import ml_router_engine
from app.schemas.routing import PromptRoutingRequest

logger = get_logger(__name__)

mcp_server = FastMCP(
    name=f"{settings.APP_NAME} - MLOps & FinOps MCP Server",
    instructions=(
        "Exposes real-time XGBoost LLM tier routing, p95 latency regression, "
        "IsolationForest anomaly detection, FinOps token cost accounting, and PSI data drift monitoring."
    ),
)


@mcp_server.tool()
async def predict_optimal_llm_tier(
    prompt: str,
    expected_output_tokens: int = 450,
    latency_sla_ms: float = 2500.0,
) -> dict[str, Any]:
    """
    Predict the optimal LLM tier, p95 latency (ms), anomaly score, and FinOps cost savings
    for a prompt using the trained XGBoost and IsolationForest pipeline.

    Args:
        prompt: Raw prompt text to analyze and route.
        expected_output_tokens: Expected completion token budget.
        latency_sla_ms: Maximum acceptable latency SLA in milliseconds.
    """
    logger.info(
        "MCP Tool [predict_optimal_llm_tier] invoked (sla=%.0fms)", latency_sla_ms)
    request = PromptRoutingRequest(
        prompt=prompt,
        expected_output_tokens=expected_output_tokens,
        latency_sla_ms=latency_sla_ms,
    )
    decision = ml_router_engine.predict_route(request)
    return decision.model_dump(mode="json")


@mcp_server.tool()
async def evaluate_population_stability_drift(
    simulate_severe_drift: bool = False,
) -> dict[str, Any]:
    """
    Compute Population Stability Index (PSI) across all 8 engineered prompt features
    to detect covariate shift and determine whether XGBoost model retraining is required.

    Args:
        simulate_severe_drift: If True, simulates a covariate shift surge to test drift alerting.
    """
    logger.info(
        "MCP Tool [evaluate_population_stability_drift] invoked (simulate_severe_drift=%s)",
        simulate_severe_drift,
    )
    baseline_df = ml_router_engine.get_baseline_dataframe()
    current_df = drift_monitor.simulate_production_window(
        baseline_df=baseline_df,
        inject_severe_drift=simulate_severe_drift,
        n_samples=300,
    )
    report = drift_monitor.evaluate_drift(
        baseline_df=baseline_df, current_df=current_df)
    return report.model_dump(mode="json")


@mcp_server.tool()
async def inspect_active_ml_model_metrics() -> dict[str, Any]:
    """
    Retrieve evaluation metrics (Accuracy, Macro-F1, ROC-AUC, Latency MAE, R2) and
    XGBoost feature importances for the currently active model bundle.
    """
    logger.info("MCP Tool [inspect_active_ml_model_metrics] invoked")
    metrics = ml_router_engine.get_current_metrics()
    return metrics.model_dump(mode="json")


@mcp_server.resource("mlops://finops/pricing-and-thresholds")
async def get_finops_pricing_and_drift_policy() -> dict[str, Any]:
    """Expose LLM tier pricing (USD per 1M tokens) and PSI drift governance thresholds."""
    return {
        "pricing_per_1m_tokens_usd": {
            "TIER_1_LOCAL_SMALL": settings.TIER_1_COST_PER_1M_TOKENS,
            "TIER_2_BALANCED_FLASH": settings.TIER_2_COST_PER_1M_TOKENS,
            "TIER_3_FRONTIER_REASONING": settings.TIER_3_COST_PER_1M_TOKENS,
        },
        "psi_drift_thresholds": {
            "warning_threshold": settings.PSI_DRIFT_WARNING_THRESHOLD,
            "critical_retraining_threshold": settings.PSI_DRIFT_CRITICAL_THRESHOLD,
        },
        "anomaly_contamination_rate": settings.ANOMALY_CONTAMINATION_RATE,
    }


if __name__ == "__main__":
    mcp_server.run()
